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
static json compact_token_config(json config) {
    if(config.contains("prompt_token_ids")) {
        const size_t prompt_count=config.at("prompt_token_ids").size();
        const size_t target_count=config.at("continuation_token_ids").size();
        config.erase("prompt_token_ids"); config.erase("continuation_token_ids");
        config["prompt_token_count"]=prompt_count; config["continuation_token_count"]=target_count;
    }
    return config;
}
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
    bool reset_peak_rss() const {
        const std::string path="/proc/"+std::to_string(pid_)+"/clear_refs";
        int fd=open(path.c_str(),O_WRONLY);
        if(fd<0) return false;
        const char value[]="5\n";
        const ssize_t written=write(fd,value,sizeof(value)-1);
        const int saved=errno; close(fd); errno=saved;
        return written==static_cast<ssize_t>(sizeof(value)-1);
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
static long current_process_peak_rss_kib() {
    std::ifstream in("/proc/self/status"); std::string line;
    while(std::getline(in,line)) if(line.rfind("VmHWM:",0)==0) { std::istringstream s(line.substr(6)); long kb=0; s>>kb; return kb; }
    return 0;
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
static double nll_sum(const json &x,const char *branch) {
    const auto &value=x.at(branch);
    if(value.contains("nll_sum")) return value.at("nll_sum").get<double>();
    double sum=0; for(const auto &v:value.at("nll_per_token")) sum+=v.get<double>(); return sum;
}
struct Row {
    std::string id, cluster_id, model, condition, gold, pred0, pred1;
    size_t tokens=0;
    double nll0=0,nll1=0;
    uint64_t kv_capacity_tokens=0, allocated_kv_bytes=0, device_allocated_kv_bytes=0;
    uint64_t full_cache_capacity_tokens=0, full_cache_allocated_kv_bytes=0, full_cache_device_allocated_kv_bytes=0;
};
struct Perf {
    std::string model, condition;
    double wall=0, rate0=0, rate1=0;
    double gpu_peak=0, baseline_gpu_peak=0, treatment_gpu_peak=0;
    long rss=0;
    bool gpu_valid=false, baseline_gpu_valid=false, treatment_gpu_valid=false;
    uint64_t kv_capacity_tokens=0, allocated_kv_bytes=0, device_allocated_kv_bytes=0;
    uint64_t full_cache_capacity_tokens=0, full_cache_allocated_kv_bytes=0, full_cache_device_allocated_kv_bytes=0;
};
static double f1(const std::vector<Row> &rows,bool treated,const std::set<std::string> &labels) {
    double sum=0; for(auto &l:labels) { size_t tp=0,fp=0,fn=0; for(auto &r:rows) { auto pred=treated?r.pred1:r.pred0; tp+=pred==l&&r.gold==l; fp+=pred==l&&r.gold!=l; fn+=pred!=l&&r.gold==l; } double den=2.0*tp+fp+fn; sum+=den?2.0*tp/den:0; } return labels.empty()?0:sum/labels.size();
}
static double paired_quality_effect(const std::vector<Row> &rows, const std::string &metric,
                                    const std::set<std::string> &labels) {
    if (rows.empty()) throw std::runtime_error("Cannot evaluate an empty paired sample");
    if (metric == "mean_nll") {
        double delta = 0.0; uint64_t tokens = 0;
        for (const auto &row : rows) { delta += row.nll1 - row.nll0; tokens += row.tokens; }
        if (!tokens) throw std::runtime_error("mean_nll has no token denominator");
        return delta / tokens;
    }
    if (metric == "accuracy") {
        double delta = 0.0;
        for (const auto &row : rows) delta += double(row.pred1 == row.gold) - double(row.pred0 == row.gold);
        return delta / rows.size();
    }
    if (metric == "macro_f1") return f1(rows, true, labels) - f1(rows, false, labels);
    throw std::runtime_error("Unsupported quality metric: " + metric);
}
static std::string cluster_key(const Row &row) { return row.cluster_id.empty() ? row.id : row.cluster_id; }
using ClusterGroups = std::vector<std::vector<size_t>>;
static ClusterGroups make_cluster_groups(const std::vector<Row> &rows) {
    std::map<std::string,std::vector<size_t>> by_cluster;
    for(size_t i=0;i<rows.size();++i) by_cluster[cluster_key(rows[i])].push_back(i);
    ClusterGroups groups; groups.reserve(by_cluster.size());
    for(auto &entry:by_cluster) groups.push_back(std::move(entry.second));
    return groups;
}
static std::vector<Row> resample_clusters(const std::vector<Row> &rows, const ClusterGroups &groups,
                                          const std::vector<size_t> &selected) {
    std::vector<Row> draw;
    draw.reserve(rows.size());
    for(size_t group_index:selected) {
        if(group_index>=groups.size()) throw std::runtime_error("Cluster bootstrap index out of range");
        for(size_t row_index:groups[group_index]) draw.push_back(rows[row_index]);
    }
    return draw;
}
static std::vector<Row> bootstrap_draw(const std::vector<Row> &rows, const ClusterGroups &groups,
                                      bool by_cluster, std::mt19937_64 &rng) {
    if(by_cluster) {
        if(groups.empty()) throw std::runtime_error("Cannot bootstrap an empty cluster set");
        std::uniform_int_distribution<size_t> pick(0,groups.size()-1);
        std::vector<size_t> selected; selected.reserve(groups.size());
        for(size_t i=0;i<groups.size();++i) selected.push_back(pick(rng));
        return resample_clusters(rows,groups,selected);
    }
    std::uniform_int_distribution<size_t> pick(0,rows.size()-1);
    std::vector<Row> draw; draw.reserve(rows.size());
    for(size_t i=0;i<rows.size();++i) draw.push_back(rows[pick(rng)]);
    return draw;
}
static double quantile_sorted(const std::vector<double> &samples, double q) {
    if (samples.empty() || !std::isfinite(q) || q < 0.0 || q > 1.0) throw std::runtime_error("Invalid quantile request");
    const double index = q * double(samples.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(index));
    const size_t hi = static_cast<size_t>(std::ceil(index));
    const double weight = index - double(lo);
    return samples[lo] * (1.0 - weight) + samples[hi] * weight;
}
static void run_analysis_self_test() {
    Row a; a.id="a"; a.gold="positive"; a.pred0="positive"; a.pred1="positive"; a.tokens=2; a.nll0=4.0; a.nll1=6.0;
    Row b; b.id="b"; b.gold="negative"; b.pred0="positive"; b.pred1="negative"; b.tokens=1; b.nll0=3.0; b.nll1=3.5;
    const std::vector<Row> rows={a,b};
    const std::set<std::string> labels={"positive","negative"};
    const double nll=paired_quality_effect(rows,"mean_nll",labels);
    const double accuracy=paired_quality_effect(rows,"accuracy",labels);
    const double macro=paired_quality_effect(rows,"macro_f1",labels);
    if(std::abs(nll-2.5/3.0)>1e-12 || std::abs(accuracy-0.5)>1e-12 || std::abs(macro-2.0/3.0)>1e-12)
        throw std::runtime_error("paired quality-effect self-test failed");
    if(std::abs(quantile_sorted({0.0,1.0,2.0,3.0},0.5)-1.5)>1e-12)
        throw std::runtime_error("bootstrap quantile self-test failed");
    Row a2=a; a2.id="a2"; a2.cluster_id="book-a"; a.cluster_id="book-a"; b.cluster_id="book-b";
    const std::vector<Row> clustered={a,a2,b};
    const auto groups=make_cluster_groups(clustered);
    if(groups.size()!=2 || groups[0].size()!=2 || groups[1].size()!=1)
        throw std::runtime_error("book-cluster grouping self-test failed");
    const auto repeated=resample_clusters(clustered,groups,{0,0});
    if(repeated.size()!=4 || repeated[0].id!="a" || repeated[1].id!="a2" ||
       repeated[2].id!="a" || repeated[3].id!="a2")
        throw std::runtime_error("book-cluster bootstrap must resample all windows together");
}
int main(int argc,char **argv) {
 try {
    if(argc==2 && std::string(argv[1])=="--self-test-analysis") { run_analysis_self_test(); std::cout<<"analysis self-tests passed\n"; return 0; }
    std::signal(SIGINT,request_stop); std::signal(SIGTERM,request_stop); std::signal(SIGPIPE,SIG_IGN);
    bool preflight_only=argc==3 && std::string(argv[1])=="--preflight";
    if((!preflight_only && argc!=2) || (preflight_only && argc!=3)) { std::cerr<<"usage: kv-study [--preflight] experiment.toml\n"; return 2; }
    fs::path config=fs::absolute(argv[preflight_only?2:1]), base=config.parent_path(); auto raw=load_text(config); auto cfg=toml::parse(raw);
    check_keys(cfg,{"experiment","dataset","models","conditions","quality_gate"});
    auto *project=cfg["experiment"].as_table(), *dataset=cfg["dataset"].as_table(); auto *models=cfg["models"].as_array(), *conditions=cfg["conditions"].as_array();
    auto *quality_gate=cfg["quality_gate"].as_table();
    if(!project || !dataset || !models || models->empty() || !conditions || conditions->empty()) throw std::runtime_error("Need [experiment], [dataset], [[models]], [[conditions]]");
    check_keys(*project,{"runner","output_dir","context_size","threads","gpu_layers","flash_attention","monitor_gpu","monitor_gpu_index","bootstrap_samples","bootstrap_seed","permutation_samples","baseline_tolerance","worker_timeout_seconds","worker_retries","prefill_batch"});
    check_keys(*dataset,{"task","path","url","sha256","max_examples","format","expected_clusters"});
    const int64_t expected_clusters_raw=get_int(*dataset,"expected_clusters",0);
    if(expected_clusters_raw<0 || expected_clusters_raw>INT32_MAX) throw std::runtime_error("dataset.expected_clusters must be a nonnegative int32");
    const size_t expected_clusters=static_cast<size_t>(expected_clusters_raw);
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
    std::ifstream din(prepared_path); if(!din) throw std::runtime_error("Cannot read prepared dataset");
    std::string line; std::vector<json> records; std::set<std::string> ids, label_universe, observed_clusters;
    bool tokenized_dataset=false, dataset_mode_set=false, has_explicit_clusters=false;
    std::string tokenized_model_sha256;
    while(std::getline(din,line)) {
        if(line.find_first_not_of(" \t\r\n")==std::string::npos) continue;
        json r=json::parse(line);
        if(!r.contains("id") || !r["id"].is_string()) throw std::runtime_error("Each record needs a nonempty string id");
        auto id=r["id"].get<std::string>(); if(id.empty()||!ids.insert(id).second) throw std::runtime_error("Empty or duplicate id: "+id);
        const bool has_prompt_ids=r.contains("prompt_token_ids"), has_target_ids=r.contains("continuation_token_ids");
        const bool tokenized=has_prompt_ids||has_target_ids;
        if(has_prompt_ids!=has_target_ids) throw std::runtime_error("Tokenized record must contain both prompt_token_ids and continuation_token_ids: "+id);
        if(!dataset_mode_set) { tokenized_dataset=tokenized; dataset_mode_set=true; }
        else if(tokenized_dataset!=tokenized) throw std::runtime_error("Dataset cannot mix text and token-id records");
        if(task=="perplexity") {
            if(tokenized) {
                if(!r["prompt_token_ids"].is_array() || r["prompt_token_ids"].empty() ||
                   !r["continuation_token_ids"].is_array() || r["continuation_token_ids"].empty())
                    throw std::runtime_error("Tokenized perplexity record needs nonempty token-id arrays: "+id);
                if(!r.contains("tokenizer_model_sha256") || !r["tokenizer_model_sha256"].is_string())
                    throw std::runtime_error("Tokenized record needs tokenizer_model_sha256: "+id);
                const auto current_hash=r["tokenizer_model_sha256"].get<std::string>();
                if(current_hash.size()!=64 || current_hash.find_first_not_of("0123456789abcdef")!=std::string::npos)
                    throw std::runtime_error("Invalid tokenizer_model_sha256: "+id);
                if(tokenized_model_sha256.empty()) tokenized_model_sha256=current_hash;
                else if(tokenized_model_sha256!=current_hash) throw std::runtime_error("Tokenized records use different model tokenizers");
            } else {
                if(!r.contains("prompt") || !r["prompt"].is_string() || r["prompt"].get<std::string>().empty() ||
                   !r.contains("continuation") || !r["continuation"].is_string() || r["continuation"].get<std::string>().empty())
                    throw std::runtime_error("Text perplexity records need nonempty prompt and continuation strings: "+id);
            }
        } else {
            if(tokenized) throw std::runtime_error("Token-id records are currently supported only for perplexity studies");
            if(!r.contains("prompt") || !r["prompt"].is_string() || r["prompt"].get<std::string>().empty())
                throw std::runtime_error("Classification record needs a nonempty prompt: "+id);
            if(!r.contains("label") || !r["label"].is_string() || !r.contains("candidates") || !r["candidates"].is_object() || r["candidates"].size()<2 || !r["candidates"].contains(r["label"].get<std::string>())) throw std::runtime_error("Classification requires label and >=2 candidates including gold");
            std::set<std::string> current;
            for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) { if(!it.value().is_string() || it.value().get<std::string>().empty()) throw std::runtime_error("Invalid candidate"); current.insert(it.key()); }
            if(label_universe.empty()) label_universe=current; else if(label_universe!=current) throw std::runtime_error("All records must have the same candidate label set");
        }
        if(expected_clusters && !r.contains("cluster_id"))
            throw std::runtime_error("dataset.expected_clusters requires explicit cluster_id on every record: "+id);
        if(r.contains("cluster_id")) {
            if(!r["cluster_id"].is_string() || r["cluster_id"].get<std::string>().empty()) throw std::runtime_error("cluster_id must be a nonempty string: "+id);
            has_explicit_clusters=true;
        }
        const std::string cluster=r.contains("cluster_id")?r["cluster_id"].get<std::string>():id;
        observed_clusters.insert(cluster);
        records.push_back(std::move(r));
        if(max_examples && records.size()>=max_examples) break;
    }
    if(records.empty()) throw std::runtime_error("Dataset is empty");
    if(expected_clusters && observed_clusters.size()!=expected_clusters)
        throw std::runtime_error("dataset.expected_clusters mismatch: expected "+std::to_string(expected_clusters)+
                                 " explicit cluster_id values, found "+std::to_string(observed_clusters.size()));
    struct Model { std::string name,hash; fs::path path; }; std::vector<Model> ms; std::set<std::string> names;
    for(auto &v:*models) { auto *m=v.as_table(); if(!m) throw std::runtime_error("Invalid model table"); check_keys(*m,{"name","path","url","sha256"}); auto name=get_string(*m,"name"); if(name.empty()||!names.insert(name).second) throw std::runtime_error("Invalid/duplicate model name"); auto path=resolve(base,get_string(*m,"path")); auto hash=prepare_file(path,get_string(*m,"url"),get_string(*m,"sha256"),output/"download-logs"); ms.push_back({name,hash,path}); }
    if(tokenized_dataset) {
        if(ms.size()!=1) throw std::runtime_error("Pre-tokenized datasets are tied to exactly one model; use a single [[models]] entry");
        if(tokenized_model_sha256!=ms.front().hash) throw std::runtime_error("Tokenized dataset was prepared with a different model file SHA-256");
    }
    struct Condition { std::string name; json spec; std::string study_mode; std::string method_id; int kv_capacity_tokens=0; };
    std::vector<Condition> cs; names.clear(); bool has_fixed_budget=false;
    for(auto &v:*conditions) {
        auto *c=v.as_table(); if(!c) throw std::runtime_error("Invalid condition");
        check_keys(*c,{"name","study_mode","method_id","kv_capacity_tokens","policy","fraction","protected_prefix","seed","intervention","component","layer","head"});
        std::string name=get_string(*c,"name"); if(name.empty()||!names.insert(name).second) throw std::runtime_error("Invalid/duplicate condition name");
        const std::string study_mode=get_string(*c,"study_mode","postfill_ablation");
        const double fraction=get_real(*c,"fraction",0.0);
        const int64_t seed=get_int(*c,"seed",42), protect=get_int(*c,"protected_prefix",study_mode=="fixed_budget_online"?0:1);
        const int64_t layer=get_int(*c,"layer",-1), head=get_int(*c,"head",-1), budget=get_int(*c,"kv_capacity_tokens",0);
        const std::string policy=get_string(*c,"policy","random"), kind=get_string(*c,"intervention","delete"), part=get_string(*c,"component","kv");
        if(!std::isfinite(fraction)||fraction<0||fraction>1||seed<0||seed>UINT32_MAX||protect<0||protect>INT32_MAX||layer < -1||layer>INT32_MAX||head < -1||head>INT32_MAX||budget<0||budget>INT32_MAX)
            throw std::runtime_error("Invalid condition numbers: "+name);
        if(study_mode=="fixed_budget_online") {
            has_fixed_budget=true;
            if(budget<=0) throw std::runtime_error("fixed_budget_online requires positive kv_capacity_tokens: "+name);
            if((policy!="random" && policy!="oldest" && policy!="fifo" && policy!="newest" && policy!="sliding_window" && policy!="streamingllm") ||
               (policy=="sliding_window" && protect!=0) || (policy=="streamingllm" && protect==0))
                throw std::runtime_error("Unsupported fixed-budget policy/protected_prefix combination: "+policy);
            if(protect>=budget) throw std::runtime_error("protected_prefix must be smaller than kv_capacity_tokens: "+name);
            std::string method_id=get_string(*c,"method_id","");
            if(method_id.empty()) throw std::runtime_error("fixed_budget_online requires explicit method_id: "+name);
            json j={{"study_mode",study_mode},{"method_id",method_id},{"kv_capacity_tokens",budget},{"policy",policy},
                    {"fraction",0.0},{"protected_prefix",protect},{"seed",seed},{"intervention","delete"},
                    {"component","kv"},{"layer",-1},{"head",-1}};
            cs.push_back({name,j,study_mode,method_id,static_cast<int>(budget)});
        } else if(study_mode=="postfill_ablation") {
            if((policy!="random" && policy!="oldest" && policy!="newest") || (kind!="delete" && kind!="zero") ||
               (part!="k" && part!="v" && part!="kv") || (kind=="delete" && (part!="kv" || layer!=-1 || head!=-1)))
                throw std::runtime_error("Invalid intervention condition: "+name);
            json j={{"study_mode",study_mode},{"policy",policy},{"fraction",fraction},{"protected_prefix",protect},{"seed",seed},
                    {"intervention",kind},{"component",part},{"layer",layer},{"head",head}};
            cs.push_back({name,j,study_mode,"",0});
        } else {
            throw std::runtime_error("study_mode must be postfill_ablation or fixed_budget_online: "+name);
        }
    }
    if(has_fixed_budget) {
        std::map<std::string,std::string> method_signatures;
        std::map<std::string,std::set<int>> method_capacities;
        for(const auto &condition:cs) if(condition.study_mode=="fixed_budget_online") {
            const auto &spec=condition.spec;
            const std::string signature=spec.at("policy").get<std::string>()+"|"+
                std::to_string(spec.at("protected_prefix").get<int>())+"|"+
                std::to_string(spec.at("seed").get<uint32_t>());
            auto [it,inserted]=method_signatures.emplace(condition.method_id,signature);
            if(!inserted && it->second!=signature)
                throw std::runtime_error("method_id must keep policy, protected_prefix and seed fixed across B: "+condition.method_id);
            if(!method_capacities[condition.method_id].insert(condition.kv_capacity_tokens).second)
                throw std::runtime_error("duplicate B for method_id: "+condition.method_id);
        }
        if(method_capacities.empty()) throw std::runtime_error("fixed_budget_online study has no methods");
        const auto &common_grid=method_capacities.begin()->second;
        for(const auto &[method,grid]:method_capacities) if(grid!=common_grid)
            throw std::runtime_error("all methods in one fixed-budget study must use the same B grid: "+method);
    }
    std::string quality_metric, quality_decision_rule;
    double noninferiority_margin=0.0, quality_confidence=0.0;
    if(has_fixed_budget) {
        if(!quality_gate) throw std::runtime_error("fixed_budget_online studies require [quality_gate]");
        check_keys(*quality_gate,{"metric","noninferiority_margin","confidence_level","decision_rule"});
        quality_metric=get_string(*quality_gate,"metric");
        quality_decision_rule=get_string(*quality_gate,"decision_rule");
        noninferiority_margin=get_real(*quality_gate,"noninferiority_margin",-1.0);
        quality_confidence=get_real(*quality_gate,"confidence_level",-1.0);
        if(quality_metric!="mean_nll" && quality_metric!="accuracy" && quality_metric!="macro_f1")
            throw std::runtime_error("quality_gate.metric must be mean_nll, accuracy or macro_f1");
        if(quality_decision_rule!="paired_example_bootstrap_one_sided_percentile" &&
           quality_decision_rule!="paired_example_bootstrap_bonferroni_one_sided" &&
           quality_decision_rule!="paired_cluster_bootstrap_one_sided_percentile" &&
           quality_decision_rule!="paired_cluster_bootstrap_bonferroni_one_sided")
            throw std::runtime_error("quality_gate.decision_rule must select paired example- or cluster-bootstrap, with optional Bonferroni family-wise control");
        const bool cluster_gate=quality_decision_rule.rfind("paired_cluster_bootstrap_",0)==0;
        if(cluster_gate && (!has_explicit_clusters || observed_clusters.size()<2))
            throw std::runtime_error("cluster-bootstrap quality gate needs explicit cluster_id values for at least two clusters");
        if(!std::isfinite(noninferiority_margin) || noninferiority_margin<0.0)
            throw std::runtime_error("quality_gate.noninferiority_margin must be a finite nonnegative number");
        if(!std::isfinite(quality_confidence) || quality_confidence<=0.0 || quality_confidence>=1.0)
            throw std::runtime_error("quality_gate.confidence_level must be strictly between 0 and 1");
        if((task=="perplexity" && quality_metric!="mean_nll") ||
           (task=="classification" && quality_metric=="mean_nll"))
            throw std::runtime_error("quality_gate.metric is incompatible with dataset.task");
    } else if(quality_gate) {
        throw std::runtime_error("[quality_gate] is only valid when at least one fixed_budget_online condition is present");
    }
    const bool cluster_quality_gate=has_fixed_budget && quality_decision_rule.rfind("paired_cluster_bootstrap_",0)==0;
    const bool bonferroni_quality_gate=has_fixed_budget && quality_decision_rule.find("bonferroni")!=std::string::npos;
    const bool bootstrap_by_cluster=has_explicit_clusters;
    struct utsname sys{}; if(uname(&sys)!=0) throw std::runtime_error("uname failed");
    const char *visible=std::getenv("CUDA_VISIBLE_DEVICES"); json environment={{"kernel",sys.release},{"machine",sys.machine},{"cuda_visible_devices",visible?visible:"<unset>"}};
    fs::path envout=output/"gpu-environment.txt", enverr=output/"gpu-environment.log";
    if(get_int(*project,"gpu_layers",0)>0) { int rc=spawn({"nvidia-smi","--query-gpu=index,uuid,name,driver_version","--format=csv,noheader"},enverr,nullptr,envout); environment["nvidia_smi_status"]=rc; environment["nvidia_smi"]=load_text(envout); }
    json identity={{"environment",environment},{"study_format",has_fixed_budget?3:1},{"config_sha256",sha_text(raw)},{"dataset_sha256",datahash},{"prepared_sha256",prepared_hash},{"runner_sha256",sha_file(runner)},{"study_sha256",sha_file(fs::canonical("/proc/self/exe"))}};
    if(has_fixed_budget) identity["quality_gate"]={{"metric",quality_metric},{"decision_rule",quality_decision_rule},{"noninferiority_margin",noninferiority_margin},{"confidence_level",quality_confidence}};
    for(auto &m:ms) identity["models"].push_back({{"name",m.name},{"path",m.path.string()},{"sha256",m.hash}});
    fs::path root=output/sha_text(identity.dump()).substr(0,20); fs::create_directories(root/"raw"); if(!preflight_only) fs::remove(root/"COMPLETE.json"); atomic_write(root/"manifest.json",identity.dump(2)+"\n");
    auto asint=[&](const char*k,int def){ auto x=get_int(*project,k,def); if(x<0 || x>INT32_MAX) throw std::runtime_error(std::string("Invalid integer: ")+k); return int(x); };
    int context=asint("context_size",2048), threads=asint("threads",4), gpu=asint("gpu_layers",0), prefill_batch=asint("prefill_batch",1); std::string flash=get_string(*project,"flash_attention","auto");
    bool monitor=false; if(auto n=(*project)["monitor_gpu"]) { auto b=n.value<bool>(); if(!b) throw std::runtime_error("monitor_gpu must be boolean"); monitor=*b; }
    int worker_timeout=asint("worker_timeout_seconds",0), worker_retries=asint("worker_retries",1);
    if(worker_retries>10) throw std::runtime_error("worker_retries must be between 0 and 10");
    int gpu_index=asint("monitor_gpu_index",0), bootstrap=asint("bootstrap_samples",2000), permutation=asint("permutation_samples",5000), stat_seed=asint("bootstrap_seed",2026);
    if((bootstrap>0 && bootstrap<100) || (permutation>0 && permutation<100) || bootstrap>100000 || permutation>1000000) throw std::runtime_error("Invalid statistical replicate counts");
    if(has_fixed_budget && (bootstrap<100 || (quality_decision_rule.rfind("paired_cluster_bootstrap_",0)==0 ? observed_clusters.size()<2 : records.size()<2)))
        throw std::runtime_error("fixed_budget_online requires at least two independent resampling units and bootstrap_samples >= 100");
    if(context<=0 || threads<=0 || prefill_batch<1 || prefill_batch>128 || (flash!="auto" && flash!="enabled" && flash!="disabled")) throw std::runtime_error("Invalid runtime parameters");
    if(has_fixed_budget) {
        if(prefill_batch!=1) throw std::runtime_error("fixed_budget_online requires experiment.prefill_batch = 1 for strict prefill budget");
        for(const auto &condition:cs) if(condition.kv_capacity_tokens>context)
            throw std::runtime_error("kv_capacity_tokens exceeds logical context_size: "+condition.name);
    }
    json plan={{"task",task},{"dataset_path",datapath.string()},{"dataset_format",format},{"dataset_sha256",datahash},{"prepared_path",prepared_path.string()},{"prepared_sha256",prepared_hash},{"model_order",identity["models"]},{"context_size",context},{"prefill_batch",prefill_batch},{"threads",threads},{"gpu_layers_requested",gpu},{"flash_attention_requested",flash},{"monitor_gpu",monitor},{"gpu_measurement_scope","sampled global device memory per branch; not process-specific"},{"process_memory_scope","runner-worker peak RSS per reset request via /proc/PID/clear_refs and VmHWM; study-process peak recorded separately"},{"bootstrap_samples",bootstrap},{"bootstrap_unit",bootstrap_by_cluster?"cluster_id":"example_id"},{"bootstrap_independent_units",bootstrap_by_cluster?observed_clusters.size():records.size()},{"bootstrap_seed",stat_seed},{"permutation_samples",permutation},{"conditions",json::array()},{"examples",json::array()}};
    if(has_fixed_budget) {
        size_t fixed_count=0; for(const auto &condition:cs) fixed_count+=condition.study_mode=="fixed_budget_online";
        const size_t family_tests=std::max<size_t>(1,ms.size()*fixed_count);
        const double per_test_confidence=bonferroni_quality_gate
            ? 1.0-(1.0-quality_confidence)/double(family_tests) : quality_confidence;
        plan["quality_gate"]={{"metric",quality_metric},{"effect_direction","treatment_minus_full_cache"},{"harm_transform",quality_metric=="mean_nll"?"identity":"negate_effect"},{"decision_rule",quality_decision_rule},{"noninferiority_margin",noninferiority_margin},{"confidence_level",quality_confidence},{"per_test_confidence_level",per_test_confidence},{"family_tests",family_tests},{"resampling_unit",cluster_quality_gate?"cluster_id":"example_id"},{"independent_units",cluster_quality_gate?observed_clusters.size():records.size()},{"confidence_bound",cluster_quality_gate?"one_sided_upper_percentile_of_paired_cluster_bootstrap":"one_sided_upper_percentile_of_paired_example_bootstrap"},{"multiplicity_scope",bonferroni_quality_gate?"all_model_method_capacity_tests":"none"},{"bootstrap_samples",bootstrap}};
    }
    for(const auto &c:cs) plan["conditions"].push_back({{"name",c.name},{"study_mode",c.study_mode},{"method_id",c.method_id},{"kv_capacity_tokens",c.kv_capacity_tokens},{"spec",c.spec}});
    for(const auto &r:records) { json item={{"id",r["id"]},{"cluster_id",r.contains("cluster_id")?r["cluster_id"]:r["id"]}}; if(task=="classification") { item["gold_label"]=r["label"]; item["candidate_order"]=json::array(); for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) item["candidate_order"].push_back(it.key()); } else item["candidate_order"]={"__continuation__"}; plan["examples"].push_back(item); }
    atomic_write(root/"plan.json",plan.dump(2)+"\n");
    double baseline_tolerance=get_real(*project,"baseline_tolerance",0.0001); if(!std::isfinite(baseline_tolerance)||baseline_tolerance<0) throw std::runtime_error("Invalid baseline_tolerance");
    plan["baseline_tolerance"]=baseline_tolerance; atomic_write(root/"plan.json",plan.dump(2)+"\n");
    std::map<std::string,std::pair<double,size_t>> reference_baselines;
    json allitems=json::array(), specs=json::array();
    for(const auto &r:records) {
        if(r.contains("prompt_token_ids")) {
            allitems.push_back({{"id",r["id"]},{"prompt_token_ids",r["prompt_token_ids"]},
                                {"targets_token_ids",json::array({r["continuation_token_ids"]})}});
        } else {
            json targets=json::array();
            if(task=="classification") for(auto it=r["candidates"].begin();it!=r["candidates"].end();++it) targets.push_back(it.value());
            else targets.push_back(r["continuation"]);
            allitems.push_back({{"id",r["id"]},{"prompt",r["prompt"]},{"targets",targets}});
        }
    }
    for(const auto &condition:cs) {
        auto spec=condition.spec; spec["name"]=condition.name; specs.push_back(spec);
    }
    for(size_t mi=0;mi<ms.size();++mi) {
        if(stop_requested) return 130;
        fs::path report=root/("preflight-model-"+std::to_string(mi)+".json"), checkfile=root/("preflight-model-"+std::to_string(mi)+".sha256"), configfile=root/("preflight-model-"+std::to_string(mi)+".config.json"), temp=root/("preflight-model-"+std::to_string(mi)+".partial.json"), prelog=root/("preflight-model-"+std::to_string(mi)+".log");
        json pre;
        // An explicit preflight is a fresh check, not a read of a possibly stale
        // cached report from an earlier runner build.
        if(preflight_only) {
            fs::remove(report);
            fs::remove(checkfile);
        }
        if(fs::exists(report) && !fs::exists(checkfile)) fs::remove(report);
        if(fs::exists(report)) { if(load_text(checkfile)!=sha_file(report)+"\n") throw std::runtime_error("Preflight checksum mismatch: "+report.string()); pre=json::parse(load_text(report)); }
        else {
            json request={{"mode","preflight"},{"model",ms[mi].path.string()},{"context_size",context},{"threads",threads},{"gpu_layers",gpu},{"flash_attention",flash},{"items",allitems},{"conditions",specs}};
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
    measurement_csv<<"model,condition,id,candidate,attempts,baseline_reference_reused,worker_request_wall_seconds,preparation_wall_seconds,worker_request_peak_rss_kib,gpu_monitor_status,gpu_index,gpu_global_peak_mib,gpu_samples,baseline_gpu_status,baseline_gpu_peak_mib,baseline_gpu_samples,treatment_gpu_status,treatment_gpu_peak_mib,treatment_gpu_samples,kv_capacity_tokens,allocated_kv_bytes,device_allocated_kv_bytes,baseline_seconds,ablated_seconds,baseline_processed_tokens_per_sec_including_intervention,ablated_processed_tokens_per_sec_including_intervention\n";
    case_csv<<"model,condition,id,cluster_id,task,gold,prediction_baseline,prediction_ablated,tokens,gold_nll_baseline,gold_nll_ablated,delta_gold_nll\n";
    gpu_samples_csv<<"model,condition,id,candidate,branch,raw_nvidia_smi_line\n";
    for(size_t mi=0;mi<ms.size();++mi) for(size_t ci=0;ci<cs.size();++ci) for(size_t ri=0;ri<records.size();++ri) {
        auto &r=records[ri];
        json candidates=task=="classification"?r["candidates"]:
            json{{"__continuation__",r.contains("continuation_token_ids")?r["continuation_token_ids"]:r["continuation"]}};
        std::string gold=task=="classification"?r["label"].get<std::string>():"__continuation__", best0,best1; double score0=INFINITY,score1=INFINITY,gold0=0,gold1=0; size_t goldtokens=0,ki=0;
        uint64_t row_capacity_tokens=0, row_allocated_kv_bytes=0, row_device_allocated_kv_bytes=0;
        uint64_t row_full_cache_capacity_tokens=0, row_full_cache_allocated_kv_bytes=0, row_full_cache_device_allocated_kv_bytes=0;
        for(auto it=candidates.begin();it!=candidates.end();++it,++ki) {
            if(stop_requested) { std::cerr << "Stopped safely; restart with the same configuration to resume.\n"; return 130; }
            json conf=cs[ci].spec;
            conf.update({{"model",ms[mi].path.string()},{"context_size",context},{"prefill_batch",prefill_batch},
                         {"threads",threads},{"gpu_layers",gpu},{"flash_attention",flash}});
            if(r.contains("prompt_token_ids")) {
                conf["prompt_token_ids"]=r["prompt_token_ids"];
                conf["continuation_token_ids"]=it.value();
            } else {
                conf["prompt"]=r["prompt"];
                conf["continuation"]=it.value();
            }
            fs::path dir=root/"raw"/("model-"+std::to_string(mi))/("condition-"+std::to_string(ci)); fs::create_directories(dir);
            auto stem=std::to_string(ri)+"_"+std::to_string(ki);
            fs::path result=dir/(stem+".checkpoint.json"), requestfile=root/"active-request.json", temp=root/"active-result.partial.json", gpulog=root/"active-gpu-monitor.csv"; json out, measure;
            const bool fixed_budget_condition=cs[ci].study_mode=="fixed_budget_online";
            const int expected_schema=fixed_budget_condition?3:2;
            if(fs::exists(result)) {
                auto checkpoint=json::parse(load_text(result));
                if(checkpoint.value("checkpoint_schema",0)!=1 || !checkpoint.contains("payload") || !checkpoint.contains("sha256")) throw std::runtime_error("Invalid checkpoint envelope: "+result.string());
                auto payload=checkpoint.at("payload");
                if(checkpoint.at("sha256").get<std::string>()!=sha_text(payload.dump())) throw std::runtime_error("Checkpoint checksum mismatch: "+result.string());
                out=payload.at("result"); measure=payload.at("measurement");
                if(out.at("config")!=compact_token_config(conf) || out.at("schema_version")!=expected_schema) throw std::runtime_error("Checkpoint mismatch: "+result.string());
            } else {
                fs::remove(temp);
                std::cerr<<"Running model "<<mi+1<<"/"<<ms.size()<<", condition "<<ci+1<<"/"<<cs.size()<<", example "<<ri+1<<"/"<<records.size()<<", candidate "<<ki+1<<"/"<<candidates.size()<<"\n";
                fs::path workerlog=root/("worker-model-"+std::to_string(mi)+".log");
                auto invoke_worker=[&](const json &request_config,bool sample_gpu,const std::string &stage) {
                    atomic_write(requestfile,request_config.dump(2)+"\n"); fs::remove(temp);
                    const auto start=std::chrono::steady_clock::now();
                    long rss=0; json gpu_measure; int attempts=0;
                    for(;;) {
                        ++attempts;
                        if(!worker || active_model!=mi) { worker.reset(); worker=std::make_unique<Worker>(runner,workerlog,worker_timeout); active_model=mi; }
                        pid_t mon=(monitor && sample_gpu)?start_gpu_monitor(gpulog):-1;
                        try {
                            if(!worker->reset_peak_rss()) throw std::runtime_error("cannot reset worker VmHWM via /proc/PID/clear_refs");
                            worker->request(requestfile,temp);
                            rss=worker->peak_rss_kib();
                            gpu_measure=stop_gpu_monitor(mon,gpulog,gpu_index);
                            break;
                        } catch(const std::exception &e) {
                            if(mon>0) stop_gpu_monitor(mon,gpulog,gpu_index);
                            fs::remove(temp); worker.reset(); active_model=std::numeric_limits<size_t>::max();
                            if(stop_requested || attempts>worker_retries)
                                throw std::runtime_error(stage+": "+e.what()+"; see "+workerlog.string());
                            std::cerr<<"Worker request failed; restarting worker, retry "<<attempts<<"/"<<worker_retries<<": "<<e.what()<<"\n";
                        }
                    }
                    const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                    json request_result=json::parse(load_text(temp)); fs::remove(temp);
                    json expected_config=request_config;
                    if(request_config.value("mode",std::string("run"))!="release_context" &&
                       request_config.value("execution_phase",std::string("run"))=="run")
                        expected_config=compact_token_config(request_config);
                    if(request_result.at("config")!=expected_config || request_result.at("schema_version")!=expected_schema)
                        throw std::runtime_error("Unexpected runner output during "+stage);
                    json request_measure={{"attempts",attempts},{"wall_seconds",wall},
                        {"worker_request_peak_rss_kib",rss>0?json(rss):json(nullptr)},
                        {"gpu",gpu_measure},{"gpu_sample_log",(monitor && sample_gpu)?load_text_if_exists(gpulog):std::string()}};
                    return std::make_pair(request_result,request_measure);
                };

                if(fixed_budget_condition) {
                    auto measured_branch=[&](const json &prepare_config,const json &run_config,bool release_first,const std::string &label) {
                        json release_measure={{"attempts",0},{"wall_seconds",0.0},{"worker_request_peak_rss_kib",nullptr}};
                        if(release_first) {
                            json release_config=conf; release_config["mode"]="release_context";
                            auto released=invoke_worker(release_config,false,"release prior context for "+label);
                            if(!released.first.value("released",false)) throw std::runtime_error("Runner did not release prior context for "+label);
                            release_measure=released.second;
                        }
                        pid_t branch_monitor=monitor?start_gpu_monitor(gpulog):-1;
                        try {
                            auto prepared=invoke_worker(prepare_config,false,"prepare "+label);
                            if(!prepared.first.value("prepared",false)) throw std::runtime_error("Runner did not prepare context for "+label);
                            auto completed=invoke_worker(run_config,false,label);
                            json gpu_measure=stop_gpu_monitor(branch_monitor,gpulog,gpu_index);
                            long rss=0;
                            for(const json *part:{&release_measure,&prepared.second,&completed.second})
                                if(part->contains("worker_request_peak_rss_kib")&&!part->at("worker_request_peak_rss_kib").is_null())
                                    rss=std::max(rss,part->at("worker_request_peak_rss_kib").get<long>());
                            const std::string gpu_log=monitor?load_text_if_exists(gpulog):std::string();
                            json branch_measure={{"attempts",release_measure.at("attempts").get<int>()+prepared.second.at("attempts").get<int>()+completed.second.at("attempts").get<int>()},
                                {"prepare_wall_seconds",release_measure.at("wall_seconds").get<double>()+prepared.second.at("wall_seconds").get<double>()},
                                {"run_wall_seconds",completed.second.at("wall_seconds").get<double>()},
                                {"worker_request_peak_rss_kib",rss>0?json(rss):json(nullptr)},
                                {"gpu",gpu_measure},{"gpu_sample_log",gpu_log}};
                            return std::make_pair(completed.first,branch_measure);
                        } catch(...) {
                            if(branch_monitor>0) stop_gpu_monitor(branch_monitor,gpulog,gpu_index);
                            throw;
                        }
                    };
                    json prepare_full=conf; prepare_full["fixed_budget_branch"]="full_cache"; prepare_full["execution_phase"]="prepare";
                    json run_full=conf; run_full["fixed_budget_branch"]="full_cache"; run_full["execution_phase"]="run";
                    json ref_signature={{"model_sha256",ms[mi].hash},{"record_id",r["id"]},{"candidate",it.key()},
                                        {"context_size",context},{"threads",threads},{"gpu_layers",gpu},{"flash_attention",flash}};
                    const std::string ref_signature_sha=sha_text(ref_signature.dump());
                    fs::path ref_dir=root/"raw"/("model-"+std::to_string(mi))/"full-cache-reference";
                    fs::create_directories(ref_dir);
                    fs::path ref_path=ref_dir/(stem+".reference.json");
                    bool full_reused=false;
                    std::pair<json,json> full;
                    if(fs::exists(ref_path)) {
                        const json envelope=json::parse(load_text(ref_path));
                        if(envelope.value("reference_schema",0)!=1 || !envelope.contains("payload") || !envelope.contains("sha256"))
                            throw std::runtime_error("Invalid shared full-cache reference checkpoint: "+ref_path.string());
                        const json ref_payload=envelope.at("payload");
                        if(envelope.at("sha256").get<std::string>()!=sha_text(ref_payload.dump()))
                            throw std::runtime_error("Shared full-cache reference checksum mismatch: "+ref_path.string());
                        if(ref_payload.at("signature_sha256").get<std::string>()!=ref_signature_sha)
                            throw std::runtime_error("Shared full-cache reference signature mismatch: "+ref_path.string());
                        full.first=ref_payload.at("result");
                        full.second=ref_payload.at("measurement");
                        full_reused=true;
                    } else {
                        full=measured_branch(prepare_full,run_full,false,"full-cache reference");
                        json saved_result=full.first;
                        saved_result.erase("baseline"); // branch_result is the single stored copy of full-cache per-token NLL
                        json ref_payload={{"signature_sha256",ref_signature_sha},{"result",saved_result},{"measurement",full.second}};
                        json ref_envelope={{"reference_schema",1},{"sha256",sha_text(ref_payload.dump())},{"payload",ref_payload}};
                        atomic_write(ref_path,ref_envelope.dump(2)+"\n");
                    }
                    json prepare_budget=conf; prepare_budget["fixed_budget_branch"]="fixed_budget"; prepare_budget["execution_phase"]="prepare";
                    json run_budget=conf; run_budget["fixed_budget_branch"]="fixed_budget"; run_budget["execution_phase"]="run";
                    auto budget=measured_branch(prepare_budget,run_budget,true,"fixed-budget treatment");

                    if(full.first.at("prompt_token_count")!=budget.first.at("prompt_token_count") ||
                       full.first.at("continuation_token_count")!=budget.first.at("continuation_token_count"))
                        throw std::runtime_error("Full-cache and fixed-budget tokenized lengths differed");
                    out=full.first;
                    out["config"]=compact_token_config(conf);
                    out["effective"]=budget.first.at("effective");
                    json baseline_result=full.first.at("branch_result");
                    const auto baseline_nll=baseline_result.at("nll_per_token");
                    double baseline_nll_sum=0.0; for(const auto &value:baseline_nll) baseline_nll_sum+=value.get<double>();
                    baseline_result["nll_token_count"]=baseline_nll.size();
                    baseline_result["nll_sum"]=baseline_nll_sum;
                    baseline_result["nll_sha256"]=sha_text(baseline_nll.dump());
                    baseline_result.erase("nll_per_token");
                    out["baseline"]=std::move(baseline_result);
                    out["ablated"]=budget.first.at("branch_result");
                    out.erase("branch_result");
                    out["delta_mean_nll"]=out["ablated"].at("mean_nll").get<double>()-out["baseline"].at("mean_nll").get<double>();
                    const double full_wall=full.second.at("run_wall_seconds").get<double>();
                    const double budget_wall=budget.second.at("run_wall_seconds").get<double>();
                    long rss=0;
                    for(const auto *part:{&full.second,&budget.second})
                        if(!part->at("worker_request_peak_rss_kib").is_null()) rss=std::max(rss,part->at("worker_request_peak_rss_kib").get<long>());
                    const std::string full_log=full.second.at("gpu_sample_log").get<std::string>();
                    const std::string budget_log=budget.second.at("gpu_sample_log").get<std::string>();
                    measure={{"attempts",full.second.at("attempts").get<int>()+budget.second.at("attempts").get<int>()},
                             {"worker_request_wall_seconds",full_wall+budget_wall},
                             {"preparation_wall_seconds",full.second.at("prepare_wall_seconds").get<double>()+
                                                           budget.second.at("prepare_wall_seconds").get<double>()},
                             {"worker_request_peak_rss_kib",rss>0?json(rss):json(nullptr)},
                             {"gpu",budget.second.at("gpu")}, {"baseline_gpu",full.second.at("gpu")},
                             {"treatment_gpu",budget.second.at("gpu")},
                             {"baseline_request_wall_seconds",full_wall},{"treatment_request_wall_seconds",budget_wall},
                             {"baseline_gpu_sample_log",full_log},{"treatment_gpu_sample_log",budget_log},
                             {"baseline_reference_reused",full_reused}};
                } else {
                    auto run=invoke_worker(conf,true,"postfill ablation");
                    out=std::move(run.first);
                    measure={{"attempts",run.second.at("attempts")},{"worker_request_wall_seconds",run.second.at("wall_seconds")},
                             {"worker_request_peak_rss_kib",run.second.at("worker_request_peak_rss_kib")},
                             {"gpu",run.second.at("gpu")},{"gpu_sample_log",run.second.at("gpu_sample_log")}};
                }
                json payload={{"result",out},{"measurement",measure}};
                json checkpoint={{"checkpoint_schema",1},{"sha256",sha_text(payload.dump())},{"payload",payload}};
                atomic_write(result,checkpoint.dump(2)+"\n");
            }
            std::string refkey=std::to_string(mi)+":"+std::to_string(ri)+":"+std::to_string(ki);
            const double current_nll_sum=nll_sum(out,"baseline");
            const size_t current_token_count=out.at("baseline").contains("nll_token_count")
                ? out.at("baseline").at("nll_token_count").get<size_t>()
                : out.at("baseline").at("nll_per_token").size();
            auto [refit,inserted]=reference_baselines.emplace(refkey,std::make_pair(current_nll_sum,current_token_count));
            if(!inserted) {
                if(refit->second.second!=current_token_count ||
                   std::abs(refit->second.first/refit->second.second-current_nll_sum/current_token_count)>baseline_tolerance)
                    throw std::runtime_error("Baseline mean NLL differs across conditions; do not combine heterogeneous runs");
            }
            if(fixed_budget_condition) {
                const uint64_t current_capacity=out.at("ablated").at("kv_capacity_tokens").get<uint64_t>();
                const uint64_t current_bytes=out.at("ablated").at("allocated_kv_bytes").get<uint64_t>();
                const uint64_t current_device_bytes=out.at("ablated").at("device_allocated_kv_bytes").get<uint64_t>();
                const uint64_t current_full_capacity=out.at("baseline").at("kv_capacity_tokens").get<uint64_t>();
                const uint64_t current_full_bytes=out.at("baseline").at("allocated_kv_bytes").get<uint64_t>();
                const uint64_t current_full_device_bytes=out.at("baseline").at("device_allocated_kv_bytes").get<uint64_t>();
                if(row_capacity_tokens && row_capacity_tokens!=current_capacity) throw std::runtime_error("KV capacity changed across classification candidates");
                if(row_allocated_kv_bytes && row_allocated_kv_bytes!=current_bytes) throw std::runtime_error("Allocated KV bytes changed across classification candidates");
                if(row_device_allocated_kv_bytes && row_device_allocated_kv_bytes!=current_device_bytes) throw std::runtime_error("Device KV allocation changed across classification candidates");
                if(row_full_cache_capacity_tokens && row_full_cache_capacity_tokens!=current_full_capacity) throw std::runtime_error("Full-cache capacity changed across classification candidates");
                if(row_full_cache_allocated_kv_bytes && row_full_cache_allocated_kv_bytes!=current_full_bytes) throw std::runtime_error("Full-cache allocation changed across classification candidates");
                if(row_full_cache_device_allocated_kv_bytes && row_full_cache_device_allocated_kv_bytes!=current_full_device_bytes) throw std::runtime_error("Full-cache device allocation changed across classification candidates");
                row_capacity_tokens=current_capacity; row_allocated_kv_bytes=current_bytes; row_device_allocated_kv_bytes=current_device_bytes;
                row_full_cache_capacity_tokens=current_full_capacity; row_full_cache_allocated_kv_bytes=current_full_bytes;
                row_full_cache_device_allocated_kv_bytes=current_full_device_bytes;
            }
            auto &g=measure["gpu"];
            json empty_gpu=json::object();
            const json &baseline_gpu=measure.contains("baseline_gpu")?measure.at("baseline_gpu"):empty_gpu;
            const json &treatment_gpu=measure.contains("treatment_gpu")?measure.at("treatment_gpu"):empty_gpu;
            auto optional_number=[](const json &v) { return v.is_null()?std::string():number(v.get<double>()); };
            auto emit_gpu_samples=[&](const std::string &key,const std::string &branch) {
                if(!measure.contains(key) || !measure[key].is_string()) return;
                std::istringstream samples(measure[key].get<std::string>()); std::string sample_line;
                while(std::getline(samples,sample_line)) if(!sample_line.empty())
                    gpu_samples_csv<<csv(ms[mi].name)<<","<<csv(cs[ci].name)<<","<<csv(r["id"].get<std::string>())<<","<<csv(it.key())<<","<<csv(branch)<<","<<csv(sample_line)<<"\n";
            };
            if(fixed_budget_condition) {
                if(!measure.value("baseline_reference_reused",false)) emit_gpu_samples("baseline_gpu_sample_log","full_cache");
                emit_gpu_samples("treatment_gpu_sample_log","fixed_budget");
            } else {
                emit_gpu_samples("gpu_sample_log","paired_postfill_request");
            }
            if(!gpu_samples_csv) throw std::runtime_error("Failed writing gpu-samples.csv");
            const std::string preparation_wall=measure.contains("preparation_wall_seconds")?number(measure.at("preparation_wall_seconds").get<double>()):std::string();
            const std::string base_gpu_status=baseline_gpu.contains("status")?baseline_gpu.at("status").get<std::string>():std::string();
            const std::string treatment_gpu_status=treatment_gpu.contains("status")?treatment_gpu.at("status").get<std::string>():std::string();
            const std::string base_gpu_peak=baseline_gpu.contains("global_peak_mib")?optional_number(baseline_gpu.at("global_peak_mib")):std::string();
            const std::string treatment_gpu_peak=treatment_gpu.contains("global_peak_mib")?optional_number(treatment_gpu.at("global_peak_mib")):std::string();
            const std::string base_gpu_samples=baseline_gpu.contains("samples")?std::to_string(baseline_gpu.at("samples").get<int>()):std::string();
            const std::string treatment_gpu_samples=treatment_gpu.contains("samples")?std::to_string(treatment_gpu.at("samples").get<int>()):std::string();
            measurement_csv<<csv(ms[mi].name)<<","<<csv(cs[ci].name)<<","<<csv(r["id"].get<std::string>())<<","<<csv(it.key())<<","<<measure["attempts"].get<int>()<<","<<(measure.value("baseline_reference_reused",false)?"true":"false")<<","<<number(measure["worker_request_wall_seconds"].get<double>())<<","<<preparation_wall<<",";
            if(!measure["worker_request_peak_rss_kib"].is_null()) measurement_csv<<measure["worker_request_peak_rss_kib"].get<long>();
            measurement_csv<<","<<csv(g["status"].get<std::string>())<<","<<(g.contains("gpu_index")?std::to_string(g["gpu_index"].get<int>()):"")<<","<<optional_number(g["global_peak_mib"])<<","<<g["samples"].get<int>()<<",";
            measurement_csv<<csv(base_gpu_status)<<","<<base_gpu_peak<<","<<base_gpu_samples<<","<<csv(treatment_gpu_status)<<","<<treatment_gpu_peak<<","<<treatment_gpu_samples<<",";
            if(fixed_budget_condition) measurement_csv<<row_capacity_tokens<<","<<row_allocated_kv_bytes<<","<<row_device_allocated_kv_bytes;
            measurement_csv<<","<<number(out["baseline"]["elapsed_seconds"].get<double>())<<","<<number(out["ablated"]["elapsed_seconds"].get<double>())<<","<<number(out["baseline"]["processed_tokens_per_second_including_intervention"].get<double>())<<","<<number(out["ablated"]["processed_tokens_per_second_including_intervention"].get<double>())<<"\n";
            measurement_csv.flush(); if(!measurement_csv) throw std::runtime_error("Failed writing measurements.csv");
            Perf perf_row;
            perf_row.model=ms[mi].name; perf_row.condition=cs[ci].name;
            perf_row.wall=measure["worker_request_wall_seconds"].get<double>();
            perf_row.rate0=out["baseline"]["processed_tokens_per_second_including_intervention"].get<double>();
            perf_row.rate1=out["ablated"]["processed_tokens_per_second_including_intervention"].get<double>();
            perf_row.gpu_peak=g["global_peak_mib"].is_null()?0:g["global_peak_mib"].get<double>();
            perf_row.gpu_valid=!g["global_peak_mib"].is_null();
            perf_row.baseline_gpu_valid=baseline_gpu.contains("global_peak_mib")&&!baseline_gpu.at("global_peak_mib").is_null();
            perf_row.treatment_gpu_valid=treatment_gpu.contains("global_peak_mib")&&!treatment_gpu.at("global_peak_mib").is_null();
            perf_row.baseline_gpu_peak=perf_row.baseline_gpu_valid?baseline_gpu.at("global_peak_mib").get<double>():0.0;
            perf_row.treatment_gpu_peak=perf_row.treatment_gpu_valid?treatment_gpu.at("global_peak_mib").get<double>():0.0;
            perf_row.rss=measure["worker_request_peak_rss_kib"].is_null()?0:measure["worker_request_peak_rss_kib"].get<long>();
            perf_row.kv_capacity_tokens=row_capacity_tokens; perf_row.allocated_kv_bytes=row_allocated_kv_bytes;
            perf_row.device_allocated_kv_bytes=row_device_allocated_kv_bytes;
            perf_row.full_cache_capacity_tokens=row_full_cache_capacity_tokens;
            perf_row.full_cache_allocated_kv_bytes=row_full_cache_allocated_kv_bytes;
            perf_row.full_cache_device_allocated_kv_bytes=row_full_cache_device_allocated_kv_bytes;
            performance.push_back(std::move(perf_row));
            double n0=nll_sum(out,"baseline"),n1=nll_sum(out,"ablated"); if(n0<score0) {score0=n0;best0=it.key();} if(n1<score1) {score1=n1;best1=it.key();}
            if(it.key()==gold){gold0=n0;gold1=n1;goldtokens=out.at("continuation_token_count").get<size_t>();}
        }
        Row row{r["id"].get<std::string>(),r.contains("cluster_id")?r["cluster_id"].get<std::string>():r["id"].get<std::string>(),
                ms[mi].name,cs[ci].name,gold,best0,best1,goldtokens,gold0,gold1,row_capacity_tokens,row_allocated_kv_bytes,
                row_device_allocated_kv_bytes,row_full_cache_capacity_tokens,row_full_cache_allocated_kv_bytes,
                row_full_cache_device_allocated_kv_bytes}; rows.push_back(row);
        case_csv<<csv(row.model)+","+csv(row.condition)+","+csv(row.id)+","+csv(row.cluster_id)+","+task+","+csv(task=="classification"?gold:"")+","+csv(task=="classification"?best0:"")+","+csv(task=="classification"?best1:"")+","+std::to_string(goldtokens)+","+number(gold0)+","+number(gold1)+","+number(gold1-gold0)+"\n"; case_csv.flush(); if(!case_csv) throw std::runtime_error("Failed writing cases.csv");
    }
    std::string summary="model,condition,task,examples,clusters,tokens,baseline_mean_nll,ablated_mean_nll,delta_mean_nll,baseline_perplexity,ablated_perplexity,baseline_accuracy,ablated_accuracy,baseline_macro_f1,ablated_macro_f1\n";
    for(auto &m:ms) for(auto &c:cs) { std::vector<Row> sub; std::set<std::string> clusters; size_t tokens=0,correct0=0,correct1=0; double a=0,b=0; for(auto &r:rows) if(r.model==m.name&&r.condition==c.name) { sub.push_back(r);clusters.insert(cluster_key(r));tokens+=r.tokens;a+=r.nll0;b+=r.nll1; correct0+=r.gold==r.pred0;correct1+=r.gold==r.pred1; }
        if(!tokens || sub.empty()) throw std::runtime_error("Empty metric denominator");
        summary+=csv(m.name)+","+csv(c.name)+","+task+","+std::to_string(sub.size())+","+std::to_string(clusters.size())+","+std::to_string(tokens)+","+number(a/tokens)+","+number(b/tokens)+","+number((b-a)/tokens)+",";
        if(task=="classification") summary+=",,"+number(double(correct0)/sub.size())+","+number(double(correct1)/sub.size())+","+number(f1(sub,false,label_universe))+","+number(f1(sub,true,label_universe));
        else summary+=number(std::exp(a/tokens))+","+number(std::exp(b/tokens))+",,,,";
        summary+="\n";
    }
    atomic_write(root/"summary.csv",summary);
    std::string confusion="model,condition,branch,gold,predicted,count\n";
    std::string inference="model,condition,metric,estimate,ci_low_95,ci_high_95,bootstrap_samples,resampling_unit,independent_units,test,p_value,permutation_samples,seed,examples\n";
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
        const ClusterGroups groups=make_cluster_groups(sub);
        const size_t independent_units=bootstrap_by_cluster?groups.size():sub.size();
        for(int kind=0;kind<(task=="classification"?3:1);++kind) {
            double estimate=metric(sub,kind); std::vector<double> samples;
            if(bootstrap && independent_units>=2) {
                std::mt19937_64 gen(static_cast<uint64_t>(stat_seed));
                samples.reserve(bootstrap);
                for(int b=0;b<bootstrap;++b) {
                    const auto draw=bootstrap_draw(sub,groups,bootstrap_by_cluster,gen);
                    samples.push_back(metric(draw,kind));
                }
                std::sort(samples.begin(),samples.end());
            }
            std::string lo,hi; if(!samples.empty()) { lo=number(samples[static_cast<size_t>(0.025*(samples.size()-1))]); hi=number(samples[static_cast<size_t>(0.975*(samples.size()-1))]); }
            std::string test,pval,reps="0";
            if(kind==0 && permutation && independent_units>=2) {
                std::mt19937_64 gen(static_cast<uint64_t>(stat_seed)+1); std::uniform_int_distribution<int> flip(0,1);
                std::vector<double> contributions;
                if(bootstrap_by_cluster) {
                    contributions.reserve(groups.size());
                    for(const auto &group:groups) { double contribution=0.0; for(size_t i:group) contribution+=sub[i].nll1-sub[i].nll0; contributions.push_back(contribution); }
                } else {
                    contributions.reserve(sub.size()); for(const auto &r:sub) contributions.push_back(r.nll1-r.nll0);
                }
                double observed=std::accumulate(contributions.begin(),contributions.end(),0.0); size_t extreme=0;
                for(int b=0;b<permutation;++b) { double x=0; for(double contribution:contributions) x+=(flip(gen)?1:-1)*contribution; if(std::abs(x)>=std::abs(observed)-1e-12) ++extreme; }
                test=bootstrap_by_cluster?"paired_cluster_sign_flip_two_sided_monte_carlo":"paired_sign_flip_two_sided_monte_carlo";
                pval=number(double(extreme+1)/(permutation+1)); reps=std::to_string(permutation);
            } else if(kind==1 && sub.size()>=2 && !bootstrap_by_cluster) {
                int improved=0,worsened=0; for(const auto &r:sub) { improved+=(r.pred1==r.gold && r.pred0!=r.gold); worsened+=(r.pred1!=r.gold && r.pred0==r.gold); }
                int n=improved+worsened,k=std::min(improved,worsened); double p=0;
                if(n==0) p=1; else { for(int i=0;i<=k;++i) p+=std::exp(std::lgamma(n+1.0)-std::lgamma(i+1.0)-std::lgamma(n-i+1.0)-n*std::log(2.0)); p=std::min(1.0,2*p); }
                test="mcnemar_exact_two_sided"; pval=number(p);
            }
            inference+=csv(m.name)+","+csv(c.name)+","+(kind==0?"delta_mean_nll":kind==1?"delta_accuracy":"delta_macro_f1")+","+number(estimate)+","+lo+","+hi+","+std::to_string(samples.size())+","+
                (bootstrap_by_cluster?"cluster_id":"example_id")+","+std::to_string(independent_units)+","+test+","+pval+","+reps+","+std::to_string(stat_seed)+","+std::to_string(sub.size())+"\n";
        }
    }
    atomic_write(root/"confusion.csv",confusion); atomic_write(root/"inference.csv",inference);
    std::string capacity_gates="model,method_id,condition,kv_capacity_tokens,quality_metric,resampling_unit,independent_units,effect_treatment_minus_full_cache,harm_estimate,one_sided_upper_harm_bound,noninferiority_margin,confidence_level,per_test_confidence_level,decision_rule,bootstrap_samples,gate,full_cache_capacity_tokens,full_cache_kv_bytes,fixed_budget_kv_bytes,fixed_to_full_kv_byte_ratio,full_cache_device_kv_bytes,fixed_budget_device_kv_bytes,fixed_device_to_full_kv_byte_ratio,full_cache_global_peak_mib,fixed_budget_global_peak_mib,full_cache_gpu_runs_sampled,fixed_budget_gpu_runs_sampled\n";
    std::string b_star_table="model,method_id,status,B_star_tokens,selected_condition,quality_metric,resampling_unit,independent_units,estimated_harm,one_sided_upper_harm_bound,noninferiority_margin,confidence_level,decision_rule,full_cache_kv_bytes,fixed_budget_kv_bytes,fixed_to_full_kv_byte_ratio,full_cache_device_kv_bytes,fixed_budget_device_kv_bytes,fixed_device_to_full_kv_byte_ratio,full_cache_global_peak_mib,fixed_budget_global_peak_mib,extrapolated\n";
    if(has_fixed_budget) {
        struct GateSummary { double effect=0.0, harm=0.0, upper=0.0; bool pass=false; };
        std::map<std::pair<std::string,std::string>,GateSummary> gate_results;
        size_t fixed_condition_count=0;
        for(const auto &condition:cs) fixed_condition_count+=condition.study_mode=="fixed_budget_online";
        const size_t family_tests=std::max<size_t>(1,ms.size()*fixed_condition_count);
        const double per_test_confidence=bonferroni_quality_gate
            ? 1.0-(1.0-quality_confidence)/double(family_tests) : quality_confidence;
        for(const auto &m:ms) {
            std::map<std::string,std::vector<const Condition *>> by_method;
            for(const auto &condition:cs) if(condition.study_mode=="fixed_budget_online") by_method[condition.method_id].push_back(&condition);
            for(auto &[method,method_conditions]:by_method) {
                std::sort(method_conditions.begin(),method_conditions.end(),[](const Condition *a,const Condition *b) {
                    return a->kv_capacity_tokens<b->kv_capacity_tokens;
                });
                const Condition *selected=nullptr;
                for(const Condition *condition:method_conditions) {
                    std::vector<Row> sub;
                    for(const auto &row:rows) if(row.model==m.name && row.condition==condition->name) sub.push_back(row);
                    if(sub.size()!=records.size()) throw std::runtime_error("Incomplete paired rows for capacity gate: "+condition->name);
                    const double effect=paired_quality_effect(sub,quality_metric,label_universe);
                    const double harm=quality_metric=="mean_nll"?effect:-effect;
                    std::vector<double> bootstrap_harms; bootstrap_harms.reserve(bootstrap);
                    std::mt19937_64 gen(static_cast<uint64_t>(stat_seed));
                    const ClusterGroups groups=make_cluster_groups(sub);
                    const size_t independent_units=cluster_quality_gate?groups.size():sub.size();
                    if(independent_units<2) throw std::runtime_error("Insufficient independent units for capacity bootstrap: "+condition->name);
                    for(int b=0;b<bootstrap;++b) {
                        const auto draw=bootstrap_draw(sub,groups,cluster_quality_gate,gen);
                        const double draw_effect=paired_quality_effect(draw,quality_metric,label_universe);
                        bootstrap_harms.push_back(quality_metric=="mean_nll"?draw_effect:-draw_effect);
                    }
                    std::sort(bootstrap_harms.begin(),bootstrap_harms.end());
                    const double upper=quantile_sorted(bootstrap_harms,per_test_confidence);
                    const bool passes=upper<=noninferiority_margin;
                    gate_results[{m.name,condition->name}]={effect,harm,upper,passes};
                    if(passes && !selected) selected=condition;

                    uint64_t full_bytes=0,fixed_bytes=0,full_capacity=0,full_device_bytes=0,fixed_device_bytes=0;
                    if(!sub.empty()) {
                        full_bytes=sub.front().full_cache_allocated_kv_bytes;
                        fixed_bytes=sub.front().allocated_kv_bytes;
                        full_capacity=sub.front().full_cache_capacity_tokens;
                        full_device_bytes=sub.front().full_cache_device_allocated_kv_bytes;
                        fixed_device_bytes=sub.front().device_allocated_kv_bytes;
                        for(const auto &row:sub) if(row.full_cache_allocated_kv_bytes!=full_bytes || row.allocated_kv_bytes!=fixed_bytes ||
                                                     row.full_cache_device_allocated_kv_bytes!=full_device_bytes || row.device_allocated_kv_bytes!=fixed_device_bytes ||
                                                     row.full_cache_capacity_tokens!=full_capacity || row.kv_capacity_tokens!=static_cast<uint64_t>(condition->kv_capacity_tokens))
                            throw std::runtime_error("KV allocation metadata changed within a capacity condition: "+condition->name);
                    }
                    double full_gpu_peak=0.0,fixed_gpu_peak=0.0; size_t full_gpu_runs=0,fixed_gpu_runs=0;
                    for(const auto &perf_row:performance) if(perf_row.model==m.name && perf_row.condition==condition->name) {
                        if(perf_row.baseline_gpu_valid) { full_gpu_peak=std::max(full_gpu_peak,perf_row.baseline_gpu_peak); ++full_gpu_runs; }
                        if(perf_row.treatment_gpu_valid) { fixed_gpu_peak=std::max(fixed_gpu_peak,perf_row.treatment_gpu_peak); ++fixed_gpu_runs; }
                    }
                    const std::string byte_ratio=full_bytes?number(double(fixed_bytes)/double(full_bytes)):std::string();
                    const std::string device_byte_ratio=full_device_bytes?number(double(fixed_device_bytes)/double(full_device_bytes)):std::string();
                    capacity_gates+=csv(m.name)+","+csv(method)+","+csv(condition->name)+","+std::to_string(condition->kv_capacity_tokens)+","+
                        quality_metric+","+(cluster_quality_gate?"cluster_id":"example_id")+","+std::to_string(independent_units)+","+
                        number(effect)+","+number(harm)+","+number(upper)+","+number(noninferiority_margin)+","+
                        number(quality_confidence)+","+number(per_test_confidence)+","+quality_decision_rule+","+std::to_string(bootstrap)+","+
                        (passes?"pass":"fail")+","+std::to_string(full_capacity)+","+std::to_string(full_bytes)+","+std::to_string(fixed_bytes)+","+
                        byte_ratio+","+std::to_string(full_device_bytes)+","+std::to_string(fixed_device_bytes)+","+device_byte_ratio+","+
                        (full_gpu_runs?number(full_gpu_peak):std::string())+","+(fixed_gpu_runs?number(fixed_gpu_peak):std::string())+","+
                        std::to_string(full_gpu_runs)+","+std::to_string(fixed_gpu_runs)+"\n";
                }
                if(selected) {
                    const auto &gate=gate_results.at({m.name,selected->name});
                    const auto row_it=std::find_if(rows.begin(),rows.end(),[&](const Row &row){ return row.model==m.name && row.condition==selected->name; });
                    const uint64_t full_bytes=row_it==rows.end()?0:row_it->full_cache_allocated_kv_bytes;
                    const uint64_t fixed_bytes=row_it==rows.end()?0:row_it->allocated_kv_bytes;
                    const uint64_t full_device_bytes=row_it==rows.end()?0:row_it->full_cache_device_allocated_kv_bytes;
                    const uint64_t fixed_device_bytes=row_it==rows.end()?0:row_it->device_allocated_kv_bytes;
                    double full_gpu_peak=0.0,fixed_gpu_peak=0.0; size_t full_gpu_runs=0,fixed_gpu_runs=0;
                    for(const auto &perf_row:performance) if(perf_row.model==m.name && perf_row.condition==selected->name) {
                        if(perf_row.baseline_gpu_valid) { full_gpu_peak=std::max(full_gpu_peak,perf_row.baseline_gpu_peak); ++full_gpu_runs; }
                        if(perf_row.treatment_gpu_valid) { fixed_gpu_peak=std::max(fixed_gpu_peak,perf_row.treatment_gpu_peak); ++fixed_gpu_runs; }
                    }
                    b_star_table+=csv(m.name)+","+csv(method)+",noninferiority_pass,"+std::to_string(selected->kv_capacity_tokens)+","+csv(selected->name)+","+
                        quality_metric+","+(cluster_quality_gate?"cluster_id":"example_id")+","+std::to_string(cluster_quality_gate?observed_clusters.size():records.size())+","+
                        number(gate.harm)+","+number(gate.upper)+","+number(noninferiority_margin)+","+number(quality_confidence)+","+
                        quality_decision_rule+","+std::to_string(full_bytes)+","+std::to_string(fixed_bytes)+","+
                        (full_bytes?number(double(fixed_bytes)/double(full_bytes)):std::string())+","+
                        std::to_string(full_device_bytes)+","+std::to_string(fixed_device_bytes)+","+
                        (full_device_bytes?number(double(fixed_device_bytes)/double(full_device_bytes)):std::string())+","+
                        (full_gpu_runs?number(full_gpu_peak):std::string())+","+(fixed_gpu_runs?number(fixed_gpu_peak):std::string())+",false\n";
                } else {
                    b_star_table+=csv(m.name)+","+csv(method)+",no_tested_capacity_passed,,,,,,,"+number(noninferiority_margin)+","+
                        number(quality_confidence)+","+quality_decision_rule+",,,,,,,,false\n";
                }
            }
        }
        atomic_write(root/"capacity-gates.csv",capacity_gates);
        atomic_write(root/"b-star.csv",b_star_table);
    }
    std::string perf="model,condition,candidate_runs,median_worker_request_wall_seconds,median_baseline_processed_tokens_per_sec,median_treatment_processed_tokens_per_sec,max_worker_request_peak_rss_kib,kv_capacity_tokens,allocated_kv_bytes,device_allocated_kv_bytes,full_cache_capacity_tokens,full_cache_kv_bytes,full_cache_device_kv_bytes,fixed_to_full_kv_byte_ratio,fixed_device_to_full_kv_byte_ratio,max_full_cache_global_gpu_mib,max_fixed_budget_global_gpu_mib,full_cache_gpu_runs_sampled,fixed_budget_gpu_runs_sampled,max_generic_global_gpu_mib,generic_gpu_runs_sampled\n";
    for(const auto &m:ms) for(const auto &c:cs) {
        std::vector<double> wall,rate0,rate1; long rss=0; double generic_peak=0,full_peak=0,fixed_peak=0;
        size_t n_generic_gpu=0,n_full_gpu=0,n_fixed_gpu=0;
        uint64_t capacity=0,allocated=0,device_allocated=0,full_capacity=0,full_allocated=0,full_device_allocated=0;
        for(const auto &x:performance) if(x.model==m.name&&x.condition==c.name) {
            wall.push_back(x.wall); rate0.push_back(x.rate0); rate1.push_back(x.rate1); rss=std::max(rss,x.rss);
            if(x.gpu_valid) { ++n_generic_gpu; generic_peak=std::max(generic_peak,x.gpu_peak); }
            if(x.baseline_gpu_valid) { ++n_full_gpu; full_peak=std::max(full_peak,x.baseline_gpu_peak); }
            if(x.treatment_gpu_valid) { ++n_fixed_gpu; fixed_peak=std::max(fixed_peak,x.treatment_gpu_peak); }
            if(x.kv_capacity_tokens) { if(capacity && capacity!=x.kv_capacity_tokens) throw std::runtime_error("Inconsistent B in performance summary"); capacity=x.kv_capacity_tokens; }
            if(x.allocated_kv_bytes) { if(allocated && allocated!=x.allocated_kv_bytes) throw std::runtime_error("Inconsistent fixed KV bytes in performance summary"); allocated=x.allocated_kv_bytes; }
            if(x.device_allocated_kv_bytes) { if(device_allocated && device_allocated!=x.device_allocated_kv_bytes) throw std::runtime_error("Inconsistent fixed device KV bytes in performance summary"); device_allocated=x.device_allocated_kv_bytes; }
            if(x.full_cache_capacity_tokens) { if(full_capacity && full_capacity!=x.full_cache_capacity_tokens) throw std::runtime_error("Inconsistent full-cache capacity in performance summary"); full_capacity=x.full_cache_capacity_tokens; }
            if(x.full_cache_allocated_kv_bytes) { if(full_allocated && full_allocated!=x.full_cache_allocated_kv_bytes) throw std::runtime_error("Inconsistent full-cache KV bytes in performance summary"); full_allocated=x.full_cache_allocated_kv_bytes; }
            if(x.full_cache_device_allocated_kv_bytes) { if(full_device_allocated && full_device_allocated!=x.full_cache_device_allocated_kv_bytes) throw std::runtime_error("Inconsistent full-cache device KV bytes in performance summary"); full_device_allocated=x.full_cache_device_allocated_kv_bytes; }
        }
        auto median=[](std::vector<double> v) { if(v.empty()) throw std::runtime_error("No performance data"); std::sort(v.begin(),v.end()); size_t n=v.size(); return n%2?v[n/2]:(v[n/2-1]+v[n/2])/2; };
        const std::string byte_ratio=full_allocated?number(double(allocated)/double(full_allocated)):std::string();
        const std::string device_byte_ratio=full_device_allocated?number(double(device_allocated)/double(full_device_allocated)):std::string();
        perf+=csv(m.name)+","+csv(c.name)+","+std::to_string(wall.size())+","+number(median(wall))+","+number(median(rate0))+","+number(median(rate1))+","+
            (rss?std::to_string(rss):"")+","+(capacity?std::to_string(capacity):"")+","+(allocated?std::to_string(allocated):"")+","+
            (device_allocated?std::to_string(device_allocated):"")+","+(full_capacity?std::to_string(full_capacity):"")+","+
            (full_allocated?std::to_string(full_allocated):"")+","+(full_device_allocated?std::to_string(full_device_allocated):"")+","+
            byte_ratio+","+device_byte_ratio+","+(n_full_gpu?number(full_peak):"")+","+(n_fixed_gpu?number(fixed_peak):"")+","+
            std::to_string(n_full_gpu)+","+std::to_string(n_fixed_gpu)+","+(n_generic_gpu?number(generic_peak):"")+","+
            std::to_string(n_generic_gpu)+"\n";
    }
    atomic_write(root/"performance.csv",perf);
    case_csv.close(); measurement_csv.close(); gpu_samples_csv.close(); if(!case_csv || !measurement_csv || !gpu_samples_csv) throw std::runtime_error("Failed closing result tables");
    json complete={{"status","complete"},{"case_rows",rows.size()},{"candidate_runs",performance.size()},{"tables",json::object()}};
    for(const auto *name:{"cases.csv","summary.csv","confusion.csv","inference.csv","measurements.csv","performance.csv","gpu-samples.csv"}) complete["tables"][name]=sha_file(root/name);
    if(has_fixed_budget) { complete["tables"]["capacity-gates.csv"]=sha_file(root/"capacity-gates.csv"); complete["tables"]["b-star.csv"]=sha_file(root/"b-star.csv"); }
    const long study_peak_rss_kib=current_process_peak_rss_kib();
    complete["study_process_peak_rss_kib"]=study_peak_rss_kib>0?json(study_peak_rss_kib):json(nullptr);
    complete["study_process_memory_scope"]="kv-study process lifetime VmHWM; runner worker peaks are separately reset and recorded per request";
    atomic_write(root/"COMPLETE.json",complete.dump(2)+"\n");
    std::cout<<"Results: "<<root<<"\n"; return 0;
 } catch(const std::exception &e) { std::cerr<<"kv-study: "<<e.what()<<"\n"; return stop_requested?130:1; }
}
