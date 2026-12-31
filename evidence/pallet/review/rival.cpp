// The numerical kernels see only assembled hypothetical profiles.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
using namespace std;
using I=std::int8_t;
using U=std::uint64_t;
using B=std::uint8_t;
struct Column { B level=0,key=0; };
struct Board{
    Column top[7]{};
    B step(const I* rows,int command) {
        const I* item=rows+8*(command/10);
        const int left=command%10/2;
        int height=0;
        for(int k=0;k<3;k++){
            int pos=command&1?2-k:k;
            auto c=top[left+k];
            int clash=(c.key&&item[6]&&c.key!=item[6]);
            height=max(height,int(c.level)-item[pos]+clash);
        }
        int z=0;
        for(int k=0;k<3;k++){
            int pos=command&1?2-k:k;
            int level=height+item[3+pos];
            top[left+k]={B(level),B(item[7])};
            z=max(z,level);
        }
        return B(z);
    }
};
constexpr int max_h=98;
constexpr int width=16;
struct Word {
    array<B,6> w{};
    int previous=0;
    double gain=0;
    U signature=0;
    int distinct=1;
};
struct State{
    vector<Board> board;
    vector<int> labels;
};
struct Wave {
    int n;
    const I* rows;
    U *bill;
    vector<Word> saved,all;
    vector<State> states;
    vector<double> interest;
    vector<int> index,tally,chosen;
    int stamp=0;
    Wave(int n,const I* rows,U*b):n(n),rows(rows),bill(b),index(n*max_h,-1),tally(n*max_h,0) {
        for(int c=0;c<=n;c++)interest.push_back(c==0?0:-(double(c)/n)*log2(double(c)/n));
        chosen.resize(n);
    }
    State eval(Word& option,int t,bool keep) {
        State p;
        if(keep){p.board.resize(n);p.labels.resize(n);}
        int places=0;
        ++stamp;
        U sig=1469598103934665603ULL;
        for(int i=0;i<n;i++) {
            const I *table=rows+96*i;
            Board q;
            int group=0;
            if(t==1)q.step(table,option.w[0]);
            else {
                const auto& prev=states[option.previous];
                q=prev.board[i];
                group=prev.labels[i];
            }
            int value=q.step(table,option.w[t]);
            int cell=group*max_h+value;
            if(index[cell]!=stamp){
                index[cell]=stamp;chosen[places++]=cell;
                tally[cell]=0;
            }
            if(keep)p.board[i]=q;
            ++tally[cell];
            sig=(sig^U(cell))*1099511628211ULL;
        }
        option.signature=sig;
        option.distinct=places;
        option.gain=0;
        for(int j=0;j<places;j++) {
            option.gain+=interest[tally[chosen[j]]];
            if(keep)tally[chosen[j]]=j;
        }
        if(keep)for(int i=0;i<n;i++) {
            int label=t==1?0:states[option.previous].labels[i];
            int high=0;
            int left=option.w[t]%10/2;
            for(int k=0;k<3;k++)high=max(high,int(p.board[i].top[left+k].level));
            p.labels[i]=tally[label*max_h+high];
        }
        bill[1]+=n*(t==1?2:1);
        return p;
    }
    void search(B*out,U*stats,double*logs) {
        for(int t=1;t<6;t++){
            all.clear();
            if(t==1){
                for(int i=0;i<12;i++)for(int j=0;j<12;j++)for(int dx=0;dx<3;dx++)
                    for(int flip=0;flip<(dx?4:2);flip++){
                        Word option;
                        option.w[0]=10*i+(flip/2);
                        option.w[1]=10*j+2*dx+(flip%2);
                        eval(option,t,false);all.push_back(option);
                    }
            }else {
                for(int i=0;i<int(saved.size());i++)for(int action=0;action<120;action++){
                    Word option=saved[i];
                    option.previous=i;
                    option.w[t]=action;
                    eval(option,t,false);
                    all.push_back(option);
                }
            }
            bill[0]+=all.size();
            int slots=min(width,int(all.size()));
            auto cmp=[](const Word&a,const Word&b){return a.gain>b.gain;};
            stable_sort(all.begin(),all.end(),cmp);
            saved.clear();
            vector<State> updated;
            // Preserve diverse continuations before admitting duplicates.
            for(auto q:all){
                bool duplicate=false;
                for(auto &w:saved)if(q.signature==w.signature&&q.w[t]/10==w.w[t]/10)duplicate=true;
                if(duplicate){bill[2]++;continue;}
                updated.push_back(eval(q,t,true));saved.push_back(q);
                if(int(saved.size())==slots)break;
            }
            states.swap(updated);
            logs[t-1]=saved.front().gain;
            stats[3+t-1]=saved.front().distinct;
            stats[8+t-1]=saved.size();
        }
        copy_n(saved.front().w.begin(),6,out);
    }
};
}

extern "C" void buy_one(int n,const I* rows,B* out,U* counts,double* scores) {
    Wave beam(n,rows,counts);
    beam.search(out,counts,scores);
}

extern "C" void run(int n,int m,int width,const I* rows,const B* commands,B* replies){
    for(int i=0;i<n;i++)for(int j=0;j<m;j++){
        Board q;
        for(int k=0;k<width;k++)*replies++=q.step(rows+96*i,commands[width*j+k]);
    }
}

// Scores against the same independent artificial longer jobs for every
// candidate. Also compute the unrestricted empirical majority hit count.
extern "C" void utility(int n,int m,int length,const I* data,const B* jobs,U* score) {
    vector<B> result(n*length);
    int bins[16][max_h];
    for(int j=0;j<m;j++) {
        std::memset(bins,0,sizeof(bins));
        for(int i=0;i<n;i++){
            Board q;
            for(int k=0;k<length;k++){
                B ans=q.step(data+i*96,jobs[j*length+k]);
                result[i*length+k]=ans;
                ++bins[k][ans];
            }
        }
        for(int i=0;i<n;i++) {
            int hits=0;
            for(int k=0;k<length;k++)hits+=bins[k][result[i*length+k]];
            score[i]+=hits;
        }
        for(int k=0;k<length;k++)
            score[n]+=*max_element(bins[k],bins[k]+max_h);
    }
}
