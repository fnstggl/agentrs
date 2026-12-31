// Independent conditional inference replay. Compare each registered
// retained candidate with full forward simulation in the Python reader.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using Row=std::array<int,8>;
using Domain=std::vector<Row>;
using Model=std::array<Row,12>;
using Bill=std::int64_t;
const Row old={0,0,0,4,4,4,0,0};

int max_height(const Row& v) {return *std::max_element(v.begin()+3,v.begin()+6);}
struct Span {
    int lo=99,hi=-99;
    void see(int v){lo=std::min(lo,v);hi=std::max(hi,v);}
};
struct Box {
    Span crown,by_input[3],by_output[3];
    int from=0,to=0;
    void include(const Row& r) {
        int c=max_height(r);
        crown.see(c);
        for(int j=0;j<3;++j){
            by_input[j].see(c-r[j]);
            by_output[j].see(r[3+j]-c);
        }
        from|=1<<r[6]; to|=1<<r[7];
    }
};
struct Support {
    int type=0,face=0,value=0;
};
struct Reading {
    int id=0,target=0;
    Support below[3];
    bool possible(const std::array<Box,12>& boxes)const {
        auto& in=boxes[id];
        int maximum=in.crown.hi;
        if(in.crown.lo>target)return false;
        for(int j=0;j<3;++j){
            auto [s,f,h]=below[j];
            if(!h)continue;
            auto& prior=boxes[s];
            auto& p=prior.by_output[f];
            auto& b=in.by_input[j];
            int extra=(prior.to|in.from);
            int least=extra<=1?0:((prior.to&in.from)==0&&s&&id);
            int most=s&&id&&extra==6;
            if(h+p.lo+b.lo+least>target)return false;
            maximum=std::max(maximum,h+p.hi+b.hi+most);
        }
        return maximum>=target;
    }
    int penalty(const Model& q) const {
        int offset=0;
        auto& p=q[id];
        for(int j=0;j<3;++j){
            auto [s,f,h]=below[j];
            if(h){
                auto& prev=q[s];
                int exposed=h-max_height(prev)+prev[f+3];
                offset=std::max(offset,exposed-p[j]+(prev[7]*p[6]==2));
            }
        }
        int mismatch=std::abs(offset+max_height(p)-target);
        return mismatch+(mismatch!=0);
    }
};
struct Case {
    Domain rows[12];
    std::vector<Reading> tape;
    std::array<Box,12> bounds;
    std::vector<int> dependencies[12];
    std::vector<int> variables;
    std::mt19937 stream;
    int steps;
    Bill* ledger;
    Case(int m,int n,int t,const int* x,const int* y,Bill* bill):stream(695155+m),steps(t),ledger(bill) {
        for(int order=0;order<n;++order){
            std::array<Support,7> top{};
            for(int i=0;i<6;++i){
                int z=*x++;
                Reading a;
                a.id=z/10;
                a.target=*y++;
                bool used[12]={};
                used[a.id]=true;
                for(int j=0;j<3;++j){
                    int at=z%10/2+(z%2?2-j:j);
                    a.below[j]=top[at];
                    used[top[at].type]=true;
                    top[at]={a.id,j,a.target};
                }
                for(int k=1;k<12;++k)if(used[k])dependencies[k].push_back(int(tape.size()));
                tape.push_back(a);
            }
        }
        rows[0].push_back(old);
        Domain legal;
        if(m==1){
            for(int h=3;h<=5;h++)legal.push_back({0,0,0,h,h,h,0,0});
        }else{
            for(int b=0;b<27;b++){
                int i=b/9,j=b/3%3,k=b%3;
                if(i*j*k)continue;
                for(int h=0;h<27;h++){
                    Row v={i,j,k,3+h/9,3+h/3%3,3+h%3,0,0};
                    if(m==2)legal.push_back(v);
                    else for(int a:{1,2})for(int c:{1,2}){
                        v[6]=a;v[7]=c;legal.push_back(v);
                    }
                }
            }
        }
        for(int i=1;i<=11;i++)rows[i]=legal;
        for(int i=0;i<12;i++){
            ledger[12]+=rows[i].size();
            for(auto& v:rows[i])bounds[i].include(v);
        }
    }
    bool refine(){
        int before;
        do{
            before=ledger[15];
            ++ledger[13];
            for(int k=1;k<=11;++k){
                Domain next;
                Box updated;
                for(const auto& r:rows[k]){
                    bounds[k]=Box{};
                    bounds[k].include(r);
                    bool valid=true;
                    for(int q:dependencies[k]){
                        ++ledger[14];
                        if(!tape[q].possible(bounds)){
                            valid=false;
                            break;
                        }
                    }
                    if(valid){
                        next.push_back(r);
                        updated.include(r);
                    } else ++ledger[15];
                }
                if(next.empty())return false;
                bounds[k]=updated;
                rows[k].swap(next);
            }
        }while(before!=ledger[15]);
        for(int k=0;k<12;k++){
            ledger[k]=rows[k].size();
            if(rows[k].size()>1)variables.push_back(k);
        }
        return true;
    }
    int local(Model& model,int k,const Row& v){
        int cost=0;
        model[k]=v;
        for(int j:dependencies[k])cost+=tape[j].penalty(model);
        ledger[16]+=dependencies[k].size();
        return cost;
    }
    void draw(int* result){
        Model u;
        for(int j=0;j<12;++j)u[j]=rows[j][stream()%rows[j].size()];
        int objective=0;
        for(auto& q:tape)objective+=q.penalty(u);
        ledger[16]+=tape.size();
        int goal=objective;
        Model retained=u;
        for(int step=0;step<steps;++step){
            double temp=2.5*std::pow(.03,double(step)/steps);
            std::shuffle(variables.begin(),variables.end(),stream);
            for(int k:variables){
                auto& d=rows[k];
                int count=std::min(128,int(d.size()));
                if(d.size()>128)for(int i=0;i<128;++i)std::swap(d[i],d[i+stream()%(d.size()-i)]);
                auto incumbent=u[k];
                int oldloss=local(u,k,incumbent);
                int costs[129],minimum=costs[count]=oldloss;
                for(int j=0;j<count;j++){
                    costs[j]=local(u,k,d[j]);
                    minimum=std::min(minimum,costs[j]);
                }
                ledger[17]+=count;
                double cdf[129],sum=0;
                for(int j=0;j<=count;j++){
                    int gap=costs[j]-minimum;
                    sum+=step+1==steps?double(gap==0):std::exp(-double(gap)/temp);
                    cdf[j]=sum;
                }
                double sample=std::ldexp(stream()+0.5,-32)*sum;
                int pick=0;
                while(pick<count&&sample>=cdf[pick])++pick;
                u[k]=pick==count?incumbent:d[pick];
                objective+=costs[pick]-oldloss;
                if(objective<=goal){goal=objective;retained=u;}
            }
        }
        *result++=goal;
        for(int k=1;k<=11;k++)for(auto v:retained[k])*result++=v;
    }
};
}

extern "C" int regenerate(int mode,int n,int starts,int steps,const int* x,const int* y,int* result,std::int64_t* ledger) {
    Case b(mode,n,steps,x,y,ledger);
    if(!b.refine())return 0;
    for(int i=0;i<starts;++i)b.draw(result+89*i);
    return starts;
}
