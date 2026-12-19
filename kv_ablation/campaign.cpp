#include "toml.hpp"
#include <cerrno>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
namespace fs=std::filesystem;
static volatile std::sig_atomic_t stop_requested=0;
static void on_signal(int) { stop_requested=1; }
static fs::path relative_to(const fs::path &base,const std::string &s) { if(s.empty()) throw std::runtime_error("Empty campaign path"); fs::path p(s); return fs::absolute(p.is_absolute()?p:base/p).lexically_normal(); }
static std::string required(const toml::table &t,const char *key) { auto v=t[key].value<std::string>(); if(!v || v->empty()) throw std::runtime_error(std::string("Expected nonempty string: ")+key); return *v; }
static void check(const toml::table &t,std::initializer_list<const char*> valid) { std::set<std::string> set; for(auto *s:valid)set.insert(s); for(const auto &[k,v]:t) { (void)v; if(!set.count(std::string(k.str()))) throw std::runtime_error("Unknown campaign key: "+std::string(k.str())); } }
int main(int argc,char **argv) {
 try {
    struct sigaction action{}; action.sa_handler=on_signal; sigemptyset(&action.sa_mask); action.sa_flags=0;
    if(sigaction(SIGINT,&action,nullptr)!=0 || sigaction(SIGTERM,&action,nullptr)!=0) throw std::runtime_error("cannot install signal handlers");
    if(argc!=2) { std::cerr<<"usage: kv-campaign CAMPAIGN.toml\n"; return 2; }
    fs::path file=fs::absolute(argv[1]), base=file.parent_path(); auto config=toml::parse_file(file.string());
    check(config,{"campaign","studies"}); auto *settings=config["campaign"].as_table(); auto *studies=config["studies"].as_array();
    if(!settings || !studies || studies->empty()) throw std::runtime_error("Need [campaign] and at least one [[studies]]"); check(*settings,{"study_runner"});
    fs::path runner=relative_to(base,required(*settings,"study_runner")); if(!fs::is_regular_file(runner)) throw std::runtime_error("Study runner missing: "+runner.string());
    struct Study { std::string name; fs::path path; }; std::vector<Study> planned; std::set<std::string> names;
    for(auto &n:*studies) { auto *s=n.as_table(); if(!s) throw std::runtime_error("Invalid study"); check(*s,{"name","config"}); auto name=required(*s,"name"); if(!names.insert(name).second) throw std::runtime_error("Duplicate study name"); auto path=relative_to(base,required(*s,"config")); if(!fs::is_regular_file(path)) throw std::runtime_error("Missing study config: "+path.string()); planned.push_back({name,path}); }
    for(int phase=0;phase<2;++phase) for(size_t i=0;i<planned.size();++i) {
        if(stop_requested) return 130;
        std::cerr<<(phase==0?"Preflight ":"Campaign ")<<i+1<<"/"<<planned.size()<<": "<<planned[i].name<<"\n";
        pid_t child=fork(); if(child<0) throw std::runtime_error("fork failed");
        if(child==0) { if(phase==0) execl(runner.c_str(),runner.c_str(),"--preflight",planned[i].path.c_str(),(char*)nullptr); else execl(runner.c_str(),runner.c_str(),planned[i].path.c_str(),(char*)nullptr); _exit(127); }
        int status=0; while(waitpid(child,&status,0)<0) { if(errno==EINTR) { if(stop_requested) kill(child,SIGTERM); continue; } throw std::runtime_error("waitpid failed"); }
        if(stop_requested) { std::cerr<<"Campaign stopped. Re-run the same command to resume.\n"; return 130; }
        if(!WIFEXITED(status) || WEXITSTATUS(status)!=0) { std::cerr<<"Study failed: "<<planned[i].name<<". Previous checkpoints are preserved; fix the error and rerun.\n"; return 1; }
    }
    std::cerr<<"All campaign studies completed. Inspect each COMPLETE.json and its tables.\n"; return 0;
 } catch(const std::exception &e) { std::cerr<<"kv-campaign: "<<e.what()<<"\n"; return 1; }
}
