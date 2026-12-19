#include "toml.hpp"
#include "json.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <csignal>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <poll.h>
#include <memory>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/types.h>
#include <sys/file.h>
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
namespace fs = std::filesystem;
using json = nlohmann::json;
static volatile std::sig_atomic_t stop_requested = 0;
static void request_stop(int) { stop_requested = 1; }
static std::string sha_stream(std::istream & in) {
    EVP_MD_CTX *p = EVP_MD_CTX_new(); if (!p) throw std::runtime_error("EVP allocation failed");
    if (EVP_DigestInit_ex(p, EVP_sha256(), nullptr) != 1) { EVP_MD_CTX_free(p); throw std::runtime_error("SHA init failed"); }
    char buf[65536];
    while (in) { in.read(buf, sizeof(buf)); auto n = in.gcount(); if (n && EVP_DigestUpdate(p, buf, size_t(n)) != 1) { EVP_MD_CTX_free(p); throw std::runtime_error("SHA update failed"); } }
    if (!in.eof()) { EVP_MD_CTX_free(p); throw std::runtime_error("SHA read failed"); }
    unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int len=0;
    if (EVP_DigestFinal_ex(p, digest, &len) != 1) { EVP_MD_CTX_free(p); throw std::runtime_error("SHA final failed"); }
    EVP_MD_CTX_free(p); std::ostringstream s; for (unsigned i=0;i<len;++i) s<<std::hex<<std::setw(2)<<std::setfill('0')<<int(digest[i]); return s.str();
}
static std::string sha_file(const fs::path & p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("Cannot read: "+p.string()); return sha_stream(f); }
static std::string sha_text(const std::string & x) { std::istringstream s(x); return sha_stream(s); }
static std::string load_text(const fs::path & p) { std::ifstream f(p,std::ios::binary); if(!f) throw std::runtime_error("Cannot read: "+p.string()); return {std::istreambuf_iterator<char>(f),{}}; }
static std::string load_text_if_exists(const fs::path & p) { if(!fs::exists(p)) return {}; return load_text(p); }
class OutputLock {
    int fd_=-1;
public:
    explicit OutputLock(const fs::path & path) {
        fd_=open(path.c_str(),O_CREAT|O_RDWR,0600);
        if(fd_<0) throw std::runtime_error("Cannot open output lock: "+path.string());
        if(flock(fd_,LOCK_EX|LOCK_NB)!=0) {
            int saved=errno; close(fd_); fd_=-1;
            if(saved==EWOULDBLOCK || saved==EAGAIN) throw std::runtime_error("Another kv-study process is already using output_dir: "+path.parent_path().string());
            throw std::runtime_error("Cannot lock output_dir: "+path.string());
        }
    }
    ~OutputLock() { if(fd_>=0) { flock(fd_,LOCK_UN); close(fd_); } }
    OutputLock(const OutputLock &)=delete;
    OutputLock & operator=(const OutputLock &)=delete;
};
static void atomic_write(const fs::path &p, const std::string &s) {
    fs::create_directories(p.parent_path()); fs::path tmp = p.string()+".tmp";
    { std::ofstream f(tmp,std::ios::binary|std::ios::trunc); if (!f || !(f<<s)) throw std::runtime_error("Cannot write "+tmp.string()); }
    fs::rename(tmp,p);
}
static int spawn(const std::vector<std::string> &args, const fs::path &log, long * peak_rss_kib = nullptr, const fs::path &stdout_file = {}) {
    pid_t pid=fork(); if(pid<0) throw std::runtime_error("fork failed");
    if(pid==0) {
        int fd=open(log.c_str(),O_CREAT|O_WRONLY|O_TRUNC,0600); if(fd<0) _exit(126);
        if (dup2(fd,STDERR_FILENO)<0) _exit(126);
        if (!stdout_file.empty()) { int out=open(stdout_file.c_str(),O_CREAT|O_WRONLY|O_TRUNC,0600); if(out<0 || dup2(out,STDOUT_FILENO)<0) _exit(126); close(out); }
        else if (dup2(fd,STDOUT_FILENO)<0) _exit(126); close(fd);
        std::vector<char*> v; for(const auto &s:args) v.push_back(const_cast<char*>(s.c_str())); v.push_back(nullptr);
        execvp(v[0],v.data()); _exit(127);
    }
    int status=0; struct rusage usage{}; while(wait4(pid,&status,0,&usage)<0) { if(errno != EINTR) throw std::runtime_error("wait4 failed"); }
    if(peak_rss_kib) *peak_rss_kib=usage.ru_maxrss;
    return WIFEXITED(status)?WEXITSTATUS(status):128;
}
// One worker per model: the model and context survive across requests.
class Worker {
    pid_t pid_=-1; int in_=-1, out_=-1; int timeout_=0;
public:
    Worker(const fs::path &runner,const fs::path &log,int timeout):timeout_(timeout) {
        int to_child[2],from_child[2]; if(pipe(to_child)||pipe(from_child)) throw std::runtime_error("worker pipe failed");
        pid_=fork(); if(pid_<0) throw std::runtime_error("worker fork failed");
        if(pid_==0) {
            int fd=open(log.c_str(),O_CREAT|O_WRONLY|O_APPEND,0600); if(fd<0) _exit(126);
            if(dup2(to_child[0],STDIN_FILENO)<0 || dup2(from_child[1],STDOUT_FILENO)<0 || dup2(fd,STDERR_FILENO)<0) _exit(126);
            close(fd); close(to_child[0]); close(to_child[1]); close(from_child[0]); close(from_child[1]);
            execl(runner.c_str(),runner.c_str(),"--worker",(char*)nullptr); _exit(127);
        }
        close(to_child[0]); close(from_child[1]); in_=to_child[1]; out_=from_child[0];
    }
    ~Worker() {
        if(in_>=0) close(in_); if(out_>=0) close(out_);
        if(pid_>0) { kill(pid_,SIGTERM); int status=0; while(waitpid(pid_,&status,0)<0 && errno==EINTR) {} }
    }
    long peak_rss_kib() const {
        std::ifstream in("/proc/"+std::to_string(pid_)+"/status"); std::string line;
        while(std::getline(in,line)) if(line.rfind("VmHWM:",0)==0) { std::istringstream s(line.substr(6)); long kb=0; s>>kb; return kb; }
        return 0;
    }
    void request(const fs::path &infile,const fs::path &outfile) {
        std::string request=json{{"input",infile.string()},{"output",outfile.string()}}.dump()+"\n";
        size_t written=0; while(written<request.size()) { auto n=write(in_,request.data()+written,request.size()-written); if(n<0 && errno==EINTR) {if(stop_requested) throw std::runtime_error("stopped");continue;} if(n<=0) throw std::runtime_error("worker pipe closed"); written+=size_t(n); }
        std::string response; auto begin=std::chrono::steady_clock::now();
        for(;;) {
            if(stop_requested) throw std::runtime_error("stopped");
            if(timeout_>0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()>timeout_) throw std::runtime_error("worker request timed out");
            pollfd p{out_,POLLIN,0}; int rc=poll(&p,1,1000); if(rc<0 && errno==EINTR) continue; if(rc<0) throw std::runtime_error("worker poll failed"); if(rc==0) continue;
            char ch=0; auto n=read(out_,&ch,1); if(n<=0) throw std::runtime_error("worker exited before replying; inspect worker log"); if(ch=='\n') break;
            response.push_back(ch); if(response.size()>65536) throw std::runtime_error("worker protocol response too long");
        }
        auto answer=json::parse(response); if(!answer.value("ok",false)) throw std::runtime_error("worker: "+answer.value("error",std::string("unknown error")));
    }
};
static pid_t start_gpu_monitor(const fs::path &log) {
    pid_t pid=fork(); if(pid<0) throw std::runtime_error("monitor fork failed");
    if(pid==0) { int fd=open(log.c_str(),O_CREAT|O_WRONLY|O_TRUNC,0600); if(fd<0) _exit(126); dup2(fd,STDOUT_FILENO); dup2(fd,STDERR_FILENO); close(fd);
        execlp("stdbuf","stdbuf","-oL","nvidia-smi","--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits","--loop-ms=200",(char*)nullptr); _exit(127); }
    return pid;
}
static json stop_gpu_monitor(pid_t pid,const fs::path &log,int wanted) {
    if(pid<=0) return {{"status","disabled"},{"global_peak_mib",nullptr},{"samples",0}};
    kill(pid,SIGTERM); int status=0; while(waitpid(pid,&status,0)<0 && errno==EINTR) {}
    std::ifstream in(log); std::string line; double peak=-1, total=0; int samples=0;
    while(std::getline(in,line)) { int idx=-1; double used=0, capacity=0; if(std::sscanf(line.c_str()," %d , %lf , %lf",&idx,&used,&capacity)==3 && idx==wanted && used>=0) { peak=std::max(peak,used); total=capacity; ++samples; } }
    if(samples==0) return {{"status","unavailable_or_no_samples"},{"gpu_index",wanted},{"global_peak_mib",nullptr},{"samples",0}};
    return {{"status","sampled_global_gpu_memory_not_process_specific"},{"gpu_index",wanted},{"global_peak_mib",peak},{"total_mib",total},{"samples",samples}};
}
static fs::path resolve(const fs::path &base, const std::string &p) { if(p.empty()) throw std::runtime_error("Empty path"); fs::path r(p); return fs::absolute(r.is_absolute()?r:base/r).lexically_normal(); }
static std::string get_string(const toml::table &t,const std::string &k,const std::string &fallback="") {
    auto v=t[k]; if(!v) return fallback; auto x=v.value<std::string>(); if(!x) throw std::runtime_error("Expected string: "+k); return *x;
}
static int64_t get_int(const toml::table &t,const std::string &k,int64_t fallback) {
    auto v=t[k]; if(!v) return fallback; auto x=v.value<int64_t>(); if(!x) throw std::runtime_error("Expected integer: "+k); return *x;
}
static double get_real(const toml::table &t,const std::string &k,double fallback) {
    auto v=t[k]; if(!v) return fallback; auto x=v.value<double>(); if(!x) throw std::runtime_error("Expected number: "+k); return *x;
}
static void check_keys(const toml::table &t,std::initializer_list<const char*> allowed) {
    std::set<std::string> keys; for(auto *s:allowed) keys.insert(s);
    for(const auto &[k,v]:t) { (void)v; if(!keys.count(std::string(k.str()))) throw std::runtime_error("Unknown TOML key: "+std::string(k.str())); }
}
static std::string prepare_file(const fs::path &p,const std::string &url,const std::string &expected,const fs::path &logdir) {
    if(!expected.empty() && (expected.size()!=64 || expected.find_first_not_of("0123456789abcdef")!=std::string::npos)) throw std::runtime_error("SHA-256 must be 64 lowercase hex characters");
    if(!fs::exists(p)) {
        if(url.empty()) throw std::runtime_error("Missing file and no download URL: "+p.string());
        if(url.rfind("https://",0)!=0 || expected.empty()) throw std::runtime_error("Downloading requires an HTTPS URL and a known SHA-256");
        fs::create_directories(p.parent_path()); fs::create_directories(logdir); fs::path tmp=p.string()+".download-part";
        int rc=spawn({"curl","--fail","--location","--silent","--show-error","--proto","=https","--proto-redir","=https","--output",tmp.string(),"--",url},logdir/"download.log");
        if(rc!=0) { fs::remove(tmp); throw std::runtime_error("Download failed; see "+(logdir/"download.log").string()); }
        if(sha_file(tmp)!=expected) { fs::remove(tmp); throw std::runtime_error("Downloaded file SHA-256 mismatch: "+p.string()); }
        fs::rename(tmp,p);
    }
    if(!fs::is_regular_file(p)) throw std::runtime_error("Not a file: "+p.string());
    std::string hash=sha_file(p); if(!expected.empty() && expected!=hash) throw std::runtime_error("SHA-256 mismatch: "+p.string()); return hash;
}
static fs::path prepare_dataset(const std::string &format,const fs::path &input,const std::string &hash,const fs::path &out) {
    if(format=="jsonl") return input;
    if(format!="wikitext2-raw-test-zip" && format!="sst2-dev-zip") throw std::runtime_error("Unknown dataset format");
    fs::path dir=out/"prepared"/hash; fs::create_directories(dir); auto textfile=dir/"source-extracted.txt", log=dir/"extract.log", prepared=dir/"prepared.jsonl";
    std::string member=format=="sst2-dev-zip"?"SST-2/dev.tsv":"wikitext-2-raw/wiki.test.raw";
    int rc=spawn({"unzip","-p",input.string(),member},log,nullptr,textfile);
    if(rc!=0) throw std::runtime_error("unzip failed; see "+log.string());
    std::string source=load_text(textfile); std::ostringstream outdata; size_t count=0;
    if(format=="sst2-dev-zip") {
        std::istringstream in(source); std::string line; if(!std::getline(in,line)) throw std::runtime_error("Empty SST-2 dev TSV");
        if(!line.empty() && line.back()=='\r') line.pop_back(); if(line!="sentence\tlabel") throw std::runtime_error("Unexpected SST-2 dev header");
        while(std::getline(in,line)) { if(!line.empty() && line.back()=='\r') line.pop_back(); if(line.empty()) continue; auto tab=line.rfind('\t'); if(tab==std::string::npos) throw std::runtime_error("Malformed SST-2 row");
            auto sentence=line.substr(0,tab), label=line.substr(tab+1); if(label!="0" && label!="1") throw std::runtime_error("Invalid SST-2 label");
            json row={{"id","sst2-dev-"+std::to_string(count++)},{"prompt","Classify the sentiment of the sentence as positive or negative.\nSentence: "+sentence+"\nAnswer:"},{"label",label=="1"?"positive":"negative"},{"candidates",{{"positive"," positive"},{"negative"," negative"}}}}; outdata<<row.dump()<<"\n";
        }
    } else {
        // Fixed, disjoint byte chunks, split at ASCII whitespace. Not standard PPL.
        size_t start=0; while(start<source.size()) {
            while(start<source.size() && (source[start]==' '||source[start]=='\n'||source[start]=='\r'||source[start]=='\t')) ++start;
            if(source.size()-start<512) break;
            size_t mid=std::min(start+1024,source.size()-1); while(mid<source.size() && source[mid]!=' ' && source[mid]!='\n' && source[mid]!='\t' && source[mid]!='\r') ++mid;
            if(mid>=source.size()) break; size_t end=std::min(mid+512,source.size());
            while(end<source.size() && source[end]!=' ' && source[end]!='\n' && source[end]!='\t' && source[end]!='\r') ++end;
            if(end-mid<128) break;
            json row={{"id","wikitext2-test-bytes-"+std::to_string(start)+"-"+std::to_string(end)},{"prompt",source.substr(start,mid-start)},{"continuation",source.substr(mid,end-mid)}}; outdata<<row.dump()<<"\n"; ++count; start=end;
        }
    }
    if(count==0) throw std::runtime_error("Dataset preparation produced no rows"); atomic_write(prepared,outdata.str()); return prepared;
}
static std::string csv(const std::string &s) { std::string o="\""; for(char c:s){ if(c=='\"') o+='\"'; o+=c; } return o+'\"'; }
static std::string number(double n) { if(!std::isfinite(n)) throw std::runtime_error("Non-finite metric"); std::ostringstream s; s<<std::setprecision(17)<<n; return s.str(); }
static double nll_sum(const json &x,const char *branch) { double s=0; for(auto &v:x.at(branch).at("nll_per_token")) s+=v.get<double>(); return s; }
struct Row { std::string id, model, condition, gold, pred0, pred1; size_t tokens=0; double nll0=0,nll1=0; };
struct Perf { std::string model, condition; double wall, rate0, rate1, gpu_peak; long rss; bool gpu_valid; };
static double f1(const std::vector<Row> &rows,bool treated,const std::set<std::string> &labels) {
    double sum=0; for(auto &l:labels) { size_t tp=0,fp=0,fn=0; for(auto &r:rows) { auto pred=treated?r.pred1:r.pred0; tp+=pred==l&&r.gold==l; fp+=pred==l&&r.gold!=l; fn+=pred!=l&&r.gold==l; } double den=2.0*tp+fp+fn; sum+=den?2.0*tp/den:0; } return labels.empty()?0:sum/labels.size();
}
int main(int argc,char **argv) {
 try {
    std::signal(SIGINT,request_stop); std::signal(SIGTERM,request_stop); std::signal(SIGPIPE,SIG_IGN);
    bool preflight_only=argc==3 && std::string(argv[1])=="--preflight";
    if((!preflight_only && argc!=2) || (preflight_only && argc!=3)) { std::cerr<<"usage: kv-study [--preflight] experiment.toml\n"; return 2; }
    fs::path config=fs::absolute(argv[preflight_only?2:1]), base=config.parent_path(); auto raw=load_text(config); auto cfg=toml::parse(raw);
    check_keys(cfg,{"experiment","dataset","models","conditions"});
    auto *project=cfg["experiment"].as_table(), *dataset=cfg["dataset"].as_table(); auto *models=cfg["models"].as_array(), *conditions=cfg["conditions"].as_array();
    if(!project || !dataset || !models || models->empty() || !conditions || conditions->empty()) throw std::runtime_error("Need [experiment], [dataset], [[models]], [[conditions]]");
    check_keys(*project,{"runner","output_dir","context_size","threads","gpu_layers","flash_attention","monitor_gpu","monitor_gpu_index","bootstrap_samples","bootstrap_seed","permutation_samples","baseline_tolerance","worker_timeout_seconds","worker_retries","prefill_batch"});
    check_keys(*dataset,{"task","path","url","sha256","max_examples","format"});
    fs::path output=resolve(base,get_string(*project,"output_dir","study-results")); fs::create_directories(output);
    // Serialize preflight and inference against this output directory. flock is
    // released automatically on normal exit, signals, or process crashes.
    OutputLock output_lock(output/".kv-study.lock");
    fs::path runner=resolve(base,get_string(*project,"runner","../build/bin/kv-ablation")); if(!fs::exists(runner)) throw std::runtime_error("Runner missing: "+runner.string());
    std::string task=get_string(*dataset,"task"); if(task!="perplexity" && task!="classification") throw std::runtime_error("dataset.task must be perplexity or classification");
    fs::path datapath=resolve(base,get_string(*dataset,"path"));
    std::string datahash=prepare_file(datapath,get_string(*dataset,"url"),get_string(*dataset,"sha256"),output/"download-logs");
    int64_t max_raw=get_int(*dataset,"max_examples",0);
    if(max_raw<0) throw std::runtime_error("max_examples must be nonnegative");
    size_t max_examples=static_cast<size_t>(max_raw);
    auto format=get_string(*dataset,"format","jsonl");
    if((format=="wikitext2-raw-test-zip" && task!="perplexity") || (format=="sst2-dev-zip" && task!="classification")) throw std::runtime_error("Dataset format/task mismatch");
    auto prepared_path=prepare_dataset(format,datapath,datahash,output); std::string prepared_hash=sha_file(prepared_path);
    std::ifstream din(prepared_path); if(!din) throw std::runtime_error("Cannot read prepared dataset"); std::string line; std::vector<json> records; std::set<std::string> ids, label_universe;
    while(std::getline(din,line)) { if(line.find_first_not_of(" \t\r\n")==std::string::npos) continue; json r=json::parse(line); if(!r.contains("id") || !r["id"].is_string() || !r.contains("prompt") || !r["prompt"].is_string() || r["prompt"].get<std::string>().empty()) throw std::runtime_error("Each record needs nonempty string id and prompt");
        auto id=r["id"].get<std::string>(); if(id.empty()||!ids.insert(id).second) throw std::runtime_error("Empty or duplicate id: "+id);
        if(task=="perplexity") { if(!r.contains("continuation") || !r["continuation"].is_string() || r["continuation"].get<std::string>().empty()) throw std::runtime_error("Perplexity record needs continuation"); }
        else { if(!r.contains("label") || !r["label"].is_string() || !r.contains("candidates") || !r["candidates"].is_object() || r["candidates"].size()<2 || !r["candidates"].contains(r["label"].get<std::string>())) throw std::runtime_error("Classification requires label and >=2 candidates including gold");
            std::set<std::string> current;
            for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) { if(!it.value().is_string() || it.value().get<std::string>().empty()) throw std::runtime_error("Invalid candidate"); current.insert(it.key()); }
            if(label_universe.empty()) label_universe=current; else if(label_universe!=current) throw std::runtime_error("All records must have the same candidate label set"); }
        records.push_back(std::move(r)); if(max_examples && records.size()>=max_examples) break;
    }
    if(records.empty()) throw std::runtime_error("Dataset is empty");
    struct Model { std::string name,hash; fs::path path; }; std::vector<Model> ms; std::set<std::string> names;
    for(auto &v:*models) { auto *m=v.as_table(); if(!m) throw std::runtime_error("Invalid model table"); check_keys(*m,{"name","path","url","sha256"}); auto name=get_string(*m,"name"); if(name.empty()||!names.insert(name).second) throw std::runtime_error("Invalid/duplicate model name"); auto path=resolve(base,get_string(*m,"path")); auto hash=prepare_file(path,get_string(*m,"url"),get_string(*m,"sha256"),output/"download-logs"); ms.push_back({name,hash,path}); }
    struct Condition { std::string name; json spec; }; std::vector<Condition> cs; names.clear();
    for(auto &v:*conditions) { auto *c=v.as_table(); if(!c) throw std::runtime_error("Invalid condition"); check_keys(*c,{"name","policy","fraction","protected_prefix","seed","intervention","component","layer","head"}); std::string name=get_string(*c,"name"); if(name.empty()||!names.insert(name).second) throw std::runtime_error("Invalid/duplicate condition name");
        auto fraction=get_real(*c,"fraction",0.0); auto seed=get_int(*c,"seed",42); auto protect=get_int(*c,"protected_prefix",1); auto layer=get_int(*c,"layer",-1), head=get_int(*c,"head",-1);
        if(!std::isfinite(fraction)||fraction<0||fraction>1||seed<0||seed>UINT32_MAX||protect<0||protect>INT32_MAX||layer < -1||layer>INT32_MAX||head < -1||head>INT32_MAX) throw std::runtime_error("Invalid condition numbers: "+name);
        json j={{"policy",get_string(*c,"policy","random")},{"fraction",fraction},{"protected_prefix",protect},{"seed",seed},{"intervention",get_string(*c,"intervention","delete")},{"component",get_string(*c,"component","kv")},{"layer",layer},{"head",head}};
        std::string pol=j["policy"],kind=j["intervention"],part=j["component"];
        if((pol!="random" && pol!="oldest" && pol!="newest") || (kind!="delete" && kind!="zero") || (part!="k" && part!="v" && part!="kv") || (kind=="delete" && (part!="kv" || layer!=-1 || head!=-1))) throw std::runtime_error("Invalid intervention condition: "+name);
        cs.push_back({name,j}); }
    struct utsname sys{}; if(uname(&sys)!=0) throw std::runtime_error("uname failed");
    const char *visible=std::getenv("CUDA_VISIBLE_DEVICES"); json environment={{"kernel",sys.release},{"machine",sys.machine},{"cuda_visible_devices",visible?visible:"<unset>"}};
    fs::path envout=output/"gpu-environment.txt", enverr=output/"gpu-environment.log";
    if(get_int(*project,"gpu_layers",0)>0) { int rc=spawn({"nvidia-smi","--query-gpu=index,uuid,name,driver_version","--format=csv,noheader"},enverr,nullptr,envout); environment["nvidia_smi_status"]=rc; environment["nvidia_smi"]=load_text(envout); }
    json identity={{"environment",environment},{"study_format",1},{"config_sha256",sha_text(raw)},{"dataset_sha256",datahash},{"prepared_sha256",prepared_hash},{"runner_sha256",sha_file(runner)},{"study_sha256",sha_file(fs::canonical("/proc/self/exe"))}};
    for(auto &m:ms) identity["models"].push_back({{"name",m.name},{"path",m.path.string()},{"sha256",m.hash}});
    fs::path root=output/sha_text(identity.dump()).substr(0,20); fs::create_directories(root/"raw"); if(!preflight_only) fs::remove(root/"COMPLETE.json"); atomic_write(root/"manifest.json",identity.dump(2)+"\n");
    auto asint=[&](const char*k,int def){ auto x=get_int(*project,k,def); if(x<0 || x>INT32_MAX) throw std::runtime_error(std::string("Invalid integer: ")+k); return int(x); };
    int context=asint("context_size",2048), threads=asint("threads",4), gpu=asint("gpu_layers",0), prefill_batch=asint("prefill_batch",1); std::string flash=get_string(*project,"flash_attention","auto");
    bool monitor=false; if(auto n=(*project)["monitor_gpu"]) { auto b=n.value<bool>(); if(!b) throw std::runtime_error("monitor_gpu must be boolean"); monitor=*b; }
    int worker_timeout=asint("worker_timeout_seconds",0), worker_retries=asint("worker_retries",1);
    if(worker_retries>10) throw std::runtime_error("worker_retries must be between 0 and 10");
    int gpu_index=asint("monitor_gpu_index",0), bootstrap=asint("bootstrap_samples",2000), permutation=asint("permutation_samples",5000), stat_seed=asint("bootstrap_seed",2026);
    if((bootstrap>0 && bootstrap<100) || (permutation>0 && permutation<100) || bootstrap>100000 || permutation>1000000) throw std::runtime_error("Invalid statistical replicate counts");
    if(context<=0 || threads<=0 || prefill_batch<1 || prefill_batch>128 || (flash!="auto" && flash!="enabled" && flash!="disabled")) throw std::runtime_error("Invalid runtime parameters");
    json plan={{"task",task},{"dataset_path",datapath.string()},{"dataset_format",format},{"dataset_sha256",datahash},{"prepared_path",prepared_path.string()},{"prepared_sha256",prepared_hash},{"model_order",identity["models"]},{"context_size",context},{"prefill_batch",prefill_batch},{"threads",threads},{"gpu_layers_requested",gpu},{"flash_attention_requested",flash},{"monitor_gpu",monitor},{"monitor_gpu_index",gpu_index},{"bootstrap_samples",bootstrap},{"permutation_samples",permutation},{"bootstrap_seed",stat_seed},{"conditions",json::array()},{"examples",json::array()}};
    for(const auto &c:cs) plan["conditions"].push_back({{"name",c.name},{"spec",c.spec}});
    for(const auto &r:records) { json item={{"id",r["id"]}}; if(task=="classification") { item["gold_label"]=r["label"]; item["candidate_order"]=json::array(); for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) item["candidate_order"].push_back(it.key()); } else item["candidate_order"]={"__continuation__"}; plan["examples"].push_back(item); }
    atomic_write(root/"plan.json",plan.dump(2)+"\n");
    double baseline_tolerance=get_real(*project,"baseline_tolerance",0.0001); if(!std::isfinite(baseline_tolerance)||baseline_tolerance<0) throw std::runtime_error("Invalid baseline_tolerance");
    plan["baseline_tolerance"]=baseline_tolerance; atomic_write(root/"plan.json",plan.dump(2)+"\n");
    std::map<std::string,std::vector<double>> reference_baselines;
    json allitems=json::array(), specs=json::array(); int max_protect=0;
    for(const auto &r:records) { json targets=json::array(); if(task=="classification") for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) targets.push_back(it.value()); else targets.push_back(r["continuation"]); allitems.push_back({{"id",r["id"]},{"prompt",r["prompt"]},{"targets",targets}}); }
    for(const auto &condition:cs) { auto spec=condition.spec; spec["name"]=condition.name; specs.push_back(spec); max_protect=std::max(max_protect,spec["protected_prefix"].get<int>()); }
    for(size_t mi=0;mi<ms.size();++mi) {
        if(stop_requested) return 130;
        fs::path report=root/("preflight-model-"+std::to_string(mi)+".json"), checkfile=root/("preflight-model-"+std::to_string(mi)+".sha256"), configfile=root/("preflight-model-"+std::to_string(mi)+".config.json"), temp=root/("preflight-model-"+std::to_string(mi)+".partial.json"), prelog=root/("preflight-model-"+std::to_string(mi)+".log");
        json pre;
        if(fs::exists(report) && !fs::exists(checkfile)) fs::remove(report);
        if(fs::exists(report)) { if(load_text(checkfile)!=sha_file(report)+"\n") throw std::runtime_error("Preflight checksum mismatch: "+report.string()); pre=json::parse(load_text(report)); }
        else {
            json request={{"mode","preflight"},{"model",ms[mi].path.string()},{"context_size",context},{"threads",threads},{"gpu_layers",gpu},{"flash_attention",flash},{"max_protected_prefix",max_protect},{"items",allitems},{"conditions",specs}};
            atomic_write(configfile,request.dump()+"\n"); fs::remove(temp);
            std::cerr<<"Preflight "<<mi+1<<"/"<<ms.size()<<": tokenizing all examples and checking model/configuration\n";
            Worker verifier(runner,prelog,worker_timeout); verifier.request(configfile,temp); pre=json::parse(load_text(temp)); fs::rename(temp,report); atomic_write(checkfile,sha_file(report)+"\n");
        }
        if(!pre.value("passed",false)) throw std::runtime_error("Preflight found invalid examples/conditions; see "+report.string());
    }
    if(preflight_only) { std::cout<<"Preflight passed: "<<root<<"\n"; return 0; }
    size_t candidates_per_condition=0; for(const auto &r:records) candidates_per_condition+=task=="classification"?r.at("candidates").size():1;
    std::cerr<<"Planned model/candidate/condition jobs: "<<candidates_per_condition*ms.size()*cs.size()<<"; examples: "<<records.size()<<"; models: "<<ms.size()<<"; conditions: "<<cs.size()<<". Checkpoints are per job.\n";
    std::vector<Row> rows; std::vector<Perf> performance;
    std::unique_ptr<Worker> worker; size_t active_model=std::numeric_limits<size_t>::max();
    std::ofstream measurement_csv(root/"measurements.csv",std::ios::trunc), case_csv(root/"cases.csv",std::ios::trunc), gpu_samples_csv(root/"gpu-samples.csv",std::ios::trunc);
    if(!measurement_csv || !case_csv || !gpu_samples_csv) throw std::runtime_error("Cannot open incremental result tables");
    measurement_csv<<"model,condition,id,candidate,attempts,worker_request_wall_seconds,worker_lifetime_peak_rss_kib,gpu_monitor_status,gpu_index,gpu_global_peak_mib,gpu_samples,baseline_seconds,ablated_seconds,baseline_processed_tokens_per_sec_including_intervention,ablated_processed_tokens_per_sec_including_intervention\n";
    case_csv<<"model,condition,id,task,gold,prediction_baseline,prediction_ablated,tokens,gold_nll_baseline,gold_nll_ablated,delta_gold_nll\n";
    gpu_samples_csv<<"model,condition,id,candidate,raw_nvidia_smi_line\n";
    for(size_t mi=0;mi<ms.size();++mi) for(size_t ci=0;ci<cs.size();++ci) for(size_t ri=0;ri<records.size();++ri) {
        auto &r=records[ri]; json candidates=task=="classification"?r["candidates"]:json{{"__continuation__",r["continuation"]}};
        std::string gold=task=="classification"?r["label"].get<std::string>():"__continuation__", best0,best1; double score0=INFINITY,score1=INFINITY,gold0=0,gold1=0; size_t goldtokens=0,ki=0;
        for(auto it=candidates.begin();it!=candidates.end();++it,++ki) {
            if(stop_requested) { std::cerr << "Stopped safely; restart with the same configuration to resume.\n"; return 130; }
            json conf=cs[ci].spec; conf.update({{"model",ms[mi].path.string()},{"prompt",r["prompt"]},{"continuation",it.value()},{"context_size",context},{"prefill_batch",prefill_batch},{"threads",threads},{"gpu_layers",gpu},{"flash_attention",flash}});
            fs::path dir=root/"raw"/("model-"+std::to_string(mi))/("condition-"+std::to_string(ci)); fs::create_directories(dir);
            auto stem=std::to_string(ri)+"_"+std::to_string(ki);
            fs::path result=dir/(stem+".checkpoint.json"), requestfile=root/"active-request.json", temp=root/"active-result.partial.json", gpulog=root/"active-gpu-monitor.csv"; json out, measure;
            if(fs::exists(result)) {
                auto checkpoint=json::parse(load_text(result));
                if(checkpoint.value("checkpoint_schema",0)!=1 || !checkpoint.contains("payload") || !checkpoint.contains("sha256")) throw std::runtime_error("Invalid checkpoint envelope: "+result.string());
                auto payload=checkpoint.at("payload");
                if(checkpoint.at("sha256").get<std::string>()!=sha_text(payload.dump())) throw std::runtime_error("Checkpoint checksum mismatch: "+result.string());
                out=payload.at("result"); measure=payload.at("measurement");
                if(out.at("config")!=conf || out.at("schema_version")!=2) throw std::runtime_error("Checkpoint mismatch: "+result.string());
            } else {
                atomic_write(requestfile,conf.dump(2)+"\n"); fs::remove(temp); std::cerr<<"Running model "<<mi+1<<"/"<<ms.size()<<", condition "<<ci+1<<"/"<<cs.size()<<", example "<<ri+1<<"/"<<records.size()<<", candidate "<<ki+1<<"/"<<candidates.size()<<"\n";
                fs::path workerlog=root/("worker-model-"+std::to_string(mi)+".log");
                auto start=std::chrono::steady_clock::now(); long rss=0; json gpu_measure; int attempts=0;
                for(;;) {
                    ++attempts;
                    if(!worker || active_model!=mi) { worker.reset(); worker=std::make_unique<Worker>(runner,workerlog,worker_timeout); active_model=mi; }
                    pid_t mon=monitor?start_gpu_monitor(gpulog):-1;
                    try { worker->request(requestfile,temp); rss=worker->peak_rss_kib(); gpu_measure=stop_gpu_monitor(mon,gpulog,gpu_index); break; }
                    catch(const std::exception &e) {
                        if(mon>0) stop_gpu_monitor(mon,gpulog,gpu_index); fs::remove(temp); worker.reset(); active_model=std::numeric_limits<size_t>::max();
                        if(stop_requested || attempts>worker_retries) throw std::runtime_error(std::string(e.what())+"; see "+workerlog.string());
                        std::cerr<<"Worker request failed; restarting worker, retry "<<attempts<<"/"<<worker_retries<<": "<<e.what()<<"\n";
                    }
                }
                double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                out=json::parse(load_text(temp)); if(out.at("config")!=conf || out.at("schema_version")!=2) throw std::runtime_error("Unexpected runner output");
                measure={{"attempts",attempts},{"worker_request_wall_seconds",wall},{"worker_lifetime_peak_rss_kib",rss>0?json(rss):json(nullptr)},{"gpu",gpu_measure},{"gpu_sample_log",load_text_if_exists(gpulog)}};
                json payload={{"result",out},{"measurement",measure}};
                json checkpoint={{"checkpoint_schema",1},{"sha256",sha_text(payload.dump())},{"payload",payload}};
                atomic_write(result,checkpoint.dump(2)+"\n"); fs::remove(temp);
            }
            std::string refkey=std::to_string(mi)+":"+std::to_string(ri)+":"+std::to_string(ki);
            auto current_nll=out.at("baseline").at("nll_per_token").get<std::vector<double>>();
            auto [refit,inserted]=reference_baselines.emplace(refkey,current_nll);
            if(!inserted) { if(refit->second.size()!=current_nll.size()) throw std::runtime_error("Baseline token count differs across conditions"); for(size_t t=0;t<current_nll.size();++t) if(std::abs(refit->second[t]-current_nll[t])>baseline_tolerance) throw std::runtime_error("Baseline NLL differs across conditions; do not combine heterogeneous runs"); }
            auto &g=measure["gpu"]; auto optional_number=[](const json &v) { return v.is_null()?std::string():number(v.get<double>()); };
            if(measure.contains("gpu_sample_log") && measure["gpu_sample_log"].is_string()) {
                std::istringstream samples(measure["gpu_sample_log"].get<std::string>()); std::string sample_line;
                while(std::getline(samples,sample_line)) if(!sample_line.empty()) gpu_samples_csv<<csv(ms[mi].name)<<","<<csv(cs[ci].name)<<","<<csv(r["id"].get<std::string>())<<","<<csv(it.key())<<","<<csv(sample_line)<<"\n";
                if(!gpu_samples_csv) throw std::runtime_error("Failed writing gpu-samples.csv");
            }
            measurement_csv<<csv(ms[mi].name)+","+csv(cs[ci].name)+","+csv(r["id"].get<std::string>())+","+csv(it.key())+","+std::to_string(measure["attempts"].get<int>())+","+number(measure["worker_request_wall_seconds"].get<double>())+","+(measure["worker_lifetime_peak_rss_kib"].is_null()?"":std::to_string(measure["worker_lifetime_peak_rss_kib"].get<long>()))+","+csv(g["status"].get<std::string>())+","+(g.contains("gpu_index")?std::to_string(g["gpu_index"].get<int>()):"")+","+optional_number(g["global_peak_mib"])+","+std::to_string(g["samples"].get<int>())+","+number(out["baseline"]["elapsed_seconds"].get<double>())+","+number(out["ablated"]["elapsed_seconds"].get<double>())+","+number(out["baseline"]["processed_tokens_per_second_including_intervention"].get<double>())+","+number(out["ablated"]["processed_tokens_per_second_including_intervention"].get<double>())+"\n";
            measurement_csv.flush(); if(!measurement_csv) throw std::runtime_error("Failed writing measurements.csv");
            performance.push_back({ms[mi].name,cs[ci].name,measure["worker_request_wall_seconds"].get<double>(),out["baseline"]["processed_tokens_per_second_including_intervention"].get<double>(),out["ablated"]["processed_tokens_per_second_including_intervention"].get<double>(),g["global_peak_mib"].is_null()?0:g["global_peak_mib"].get<double>(),(measure["worker_lifetime_peak_rss_kib"].is_null()?0:measure["worker_lifetime_peak_rss_kib"].get<long>()),!g["global_peak_mib"].is_null()});
            double n0=nll_sum(out,"baseline"),n1=nll_sum(out,"ablated"); if(n0<score0) {score0=n0;best0=it.key();} if(n1<score1) {score1=n1;best1=it.key();}
            if(it.key()==gold){gold0=n0;gold1=n1;goldtokens=out.at("continuation_token_ids").size();}
        }
        Row row{r["id"].get<std::string>(),ms[mi].name,cs[ci].name,gold,best0,best1,goldtokens,gold0,gold1}; rows.push_back(row);
        case_csv<<csv(row.model)+","+csv(row.condition)+","+csv(row.id)+","+task+","+csv(task=="classification"?gold:"")+","+csv(task=="classification"?best0:"")+","+csv(task=="classification"?best1:"")+","+std::to_string(goldtokens)+","+number(gold0)+","+number(gold1)+","+number(gold1-gold0)+"\n"; case_csv.flush(); if(!case_csv) throw std::runtime_error("Failed writing cases.csv");
    }
    std::string summary="model,condition,task,examples,tokens,baseline_mean_nll,ablated_mean_nll,delta_mean_nll,baseline_perplexity,ablated_perplexity,baseline_accuracy,ablated_accuracy,baseline_macro_f1,ablated_macro_f1\n";
    for(auto &m:ms) for(auto &c:cs) { std::vector<Row> sub; size_t tokens=0,correct0=0,correct1=0; double a=0,b=0; for(auto &r:rows) if(r.model==m.name&&r.condition==c.name) { sub.push_back(r);tokens+=r.tokens;a+=r.nll0;b+=r.nll1; correct0+=r.gold==r.pred0;correct1+=r.gold==r.pred1; }
        if(!tokens || sub.empty()) throw std::runtime_error("Empty metric denominator");
        summary+=csv(m.name)+","+csv(c.name)+","+task+","+std::to_string(sub.size())+","+std::to_string(tokens)+","+number(a/tokens)+","+number(b/tokens)+","+number((b-a)/tokens)+",";
        if(task=="classification") summary+=",,"+number(double(correct0)/sub.size())+","+number(double(correct1)/sub.size())+","+number(f1(sub,false,label_universe))+","+number(f1(sub,true,label_universe));
        else summary+=number(std::exp(a/tokens))+","+number(std::exp(b/tokens))+",,,,";
        summary+="\n";
    }
    atomic_write(root/"summary.csv",summary);
    std::string confusion="model,condition,branch,gold,predicted,count\n";
    std::string inference="model,condition,metric,estimate,ci_low_95,ci_high_95,bootstrap_samples,test,p_value,permutation_samples,seed,examples\n";
    for(const auto &m:ms) for(const auto &c:cs) {
        std::vector<Row> sub; for(const auto &r:rows) if(r.model==m.name && r.condition==c.name) sub.push_back(r);
        if(task=="classification") for(int branch=0;branch<2;++branch) for(const auto &g:label_universe) for(const auto &p:label_universe) {
            size_t count=0; for(const auto &r:sub) if(r.gold==g && (branch?r.pred1:r.pred0)==p) ++count;
            confusion+=csv(m.name)+","+csv(c.name)+","+(branch?"ablated":"baseline")+","+csv(g)+","+csv(p)+","+std::to_string(count)+"\n";
        }
        auto metric=[&](const std::vector<Row> &v,int kind) {
            if(kind==0) { double sum=0; size_t nt=0; for(const auto &r:v) {sum+=r.nll1-r.nll0;nt+=r.tokens;} return sum/nt; }
            if(kind==1) { double n=0; for(const auto &r:v) n+=(r.pred1==r.gold)-(r.pred0==r.gold); return n/v.size(); }
            return f1(v,true,label_universe)-f1(v,false,label_universe);
        };
        for(int kind=0;kind<(task=="classification"?3:1);++kind) {
            double estimate=metric(sub,kind); std::vector<double> samples;
            if(bootstrap && sub.size()>=2) {
                std::mt19937_64 gen(static_cast<uint64_t>(stat_seed)); std::uniform_int_distribution<size_t> pick(0,sub.size()-1);
                samples.reserve(bootstrap); std::vector<Row> draw; draw.reserve(sub.size());
                for(int b=0;b<bootstrap;++b) { draw.clear(); for(size_t i=0;i<sub.size();++i) draw.push_back(sub[pick(gen)]); samples.push_back(metric(draw,kind)); }
                std::sort(samples.begin(),samples.end());
            }
            std::string lo,hi; if(!samples.empty()) { lo=number(samples[static_cast<size_t>(0.025*(samples.size()-1))]); hi=number(samples[static_cast<size_t>(0.975*(samples.size()-1))]); }
            std::string test,pval,reps="0";
            if(kind==0 && permutation && sub.size()>=2) {
                std::mt19937_64 gen(static_cast<uint64_t>(stat_seed)+1); std::uniform_int_distribution<int> flip(0,1);
                double observed=0; for(const auto &r:sub) observed+=r.nll1-r.nll0; size_t extreme=0;
                for(int b=0;b<permutation;++b) { double x=0; for(const auto &r:sub) x+=(flip(gen)?1:-1)*(r.nll1-r.nll0); if(std::abs(x)>=std::abs(observed)-1e-12) ++extreme; }
                test="paired_sign_flip_two_sided_monte_carlo"; pval=number(double(extreme+1)/(permutation+1)); reps=std::to_string(permutation);
            } else if(kind==1 && sub.size()>=2) {
                int improved=0,worsened=0; for(const auto &r:sub) { improved+=(r.pred1==r.gold && r.pred0!=r.gold); worsened+=(r.pred1!=r.gold && r.pred0==r.gold); }
                int n=improved+worsened,k=std::min(improved,worsened); double p=0;
                if(n==0) p=1; else { for(int i=0;i<=k;++i) p+=std::exp(std::lgamma(n+1.0)-std::lgamma(i+1.0)-std::lgamma(n-i+1.0)-n*std::log(2.0)); p=std::min(1.0,2*p); }
                test="mcnemar_exact_two_sided"; pval=number(p);
            }
            inference+=csv(m.name)+","+csv(c.name)+","+(kind==0?"delta_mean_nll":kind==1?"delta_accuracy":"delta_macro_f1")+","+number(estimate)+","+lo+","+hi+","+std::to_string(samples.size())+","+test+","+pval+","+reps+","+std::to_string(stat_seed)+","+std::to_string(sub.size())+"\n";
        }
    }
    atomic_write(root/"confusion.csv",confusion); atomic_write(root/"inference.csv",inference);
    std::string perf="model,condition,candidate_runs,median_worker_request_wall_seconds,median_baseline_processed_tokens_per_sec,median_ablated_processed_tokens_per_sec,max_worker_lifetime_rss_kib,max_global_gpu_mib,gpu_runs_sampled\n";
    for(const auto &m:ms) for(const auto &c:cs) { std::vector<double> wall,rate0,rate1; long rss=0; double peak=0; size_t n_gpu=0;
        for(const auto &x:performance) if(x.model==m.name&&x.condition==c.name) { wall.push_back(x.wall); rate0.push_back(x.rate0); rate1.push_back(x.rate1); rss=std::max(rss,x.rss); if(x.gpu_valid) { ++n_gpu; peak=std::max(peak,x.gpu_peak); } }
        auto median=[](std::vector<double> v) { if(v.empty()) throw std::runtime_error("No performance data"); std::sort(v.begin(),v.end()); size_t n=v.size(); return n%2?v[n/2]:(v[n/2-1]+v[n/2])/2; };
        perf+=csv(m.name)+","+csv(c.name)+","+std::to_string(wall.size())+","+number(median(wall))+","+number(median(rate0))+","+number(median(rate1))+","+(rss?std::to_string(rss):"")+","+(n_gpu?number(peak):"")+","+std::to_string(n_gpu)+"\n";
    }
    atomic_write(root/"performance.csv",perf);
    case_csv.close(); measurement_csv.close(); gpu_samples_csv.close(); if(!case_csv || !measurement_csv || !gpu_samples_csv) throw std::runtime_error("Failed closing result tables");
    json complete={{"status","complete"},{"case_rows",rows.size()},{"candidate_runs",performance.size()},{"tables",json::object()}};
    for(const auto *name:{"cases.csv","summary.csv","confusion.csv","inference.csv","measurements.csv","performance.csv","gpu-samples.csv"}) complete["tables"][name]=sha_file(root/name);
    atomic_write(root/"COMPLETE.json",complete.dump(2)+"\n");
    std::cout<<"Results: "<<root<<"\n"; return 0;
 } catch(const std::exception &e) { std::cerr<<"kv-study: "<<e.what()<<"\n"; return stop_requested?130:1; }
}
