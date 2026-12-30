// Bounded sparse set inversion. Internal kernel for sparse.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
using U=std::uint32_t;
using L=std::uint64_t;
using Id=std::uint16_t;
using Answer=std::array<Id,8>;
constexpr int NIL=-1;
struct Rest {
    U a,b,c,d;
    U zero() const{return ~(a|b|c|d);}
    U is(int n) const {
        return ((n&1)?a:~a)&((n&2)?b:~b)&((n&4)?c:~c)&((n&8)?d:~d);
    }
    Rest minus(U x)const{
        U m=x&~a,n=m&~b;
        return {a^x,b^m,c^n,d^(n&~c)};
    }
};
struct Node {
    Rest r;
    std::array<Id,4> picks;
    int score;
    bool operator<(const Node& o) const{
        return score!=o.score?score>o.score:picks<o.picks;
    }
};
struct Pair {L signature;int next;Id i,j;};
int bucket(L value,int bits) {
    value^=value>>29;
    return int((value*0x9e3779b97f4a7c15ULL)>>(64-bits));
}
int pop(U w){return __builtin_popcount(w);}
int err(const std::array<int,32>& r,int n) {
    int total=0;
    for(int i=0;i<n;++i)total+=r[i]*r[i];
    return total;
}
struct Search {
    int m,n,scale;
    const U *atom;
    const int *mult,*linear,*gram,*obs;
    std::int64_t *stats;
    std::vector<Answer> winners;
    std::vector<int> first;
    std::vector<Pair> pairs;
    int bits=10,best=100000;
    std::int64_t work=0;

    bool valid(const Answer &p) const{
        int copies=0;
        for(int i=0;i<8;++i) {
            copies=(i && p[i]==p[i-1])?copies+1:1;
            if(copies>mult[p[i]])return false;
        }
        return true;
    }
    void add(Answer p,int loss) {
        if(loss>best)return;
        std::sort(p.begin(),p.end());
        if(!valid(p))return;
        if(loss<best){winners.clear();best=loss;}
        if(winners.size()<24 && std::find(winners.begin(),winners.end(),p)==winners.end())winners.push_back(p);
    }
    void index() {
        while((1<<bits)<m*(m+1)/2) ++bits;
        first.assign(1<<bits,NIL);
        pairs.reserve(m*(m+1)/2);
        for(int i=0;i<m;++i) for(int j=i+(mult[i]==1);j<m;++j) {
            L s=L(atom[i]^atom[j])<<32 | (atom[i]&atom[j]);
            int h=bucket(s,bits);
            pairs.push_back({s,first[h],Id(i),Id(j)});
            first[h]=int(pairs.size()-1);
        }
        stats[1]=pairs.size();
    }
    void finish(const Node& u) {
        ++stats[2];
        const U z=u.r.zero(),ones=u.r.is(1),threes=u.r.is(3),four=u.r.is(4);
        Id candidates[1320];
        int priority[1320];
        int count=0;
        for(int i=0;i<m;++i)
            if(!(atom[i]&z) && (atom[i]&four)==four)candidates[count++]=i;
        stats[3]+=m;
        // Restrict the first pair to atoms near the residual, leaving the
        // other pair unpruned. The dictionary index can supply any complement.
        if(count>96){
            for(int k=0;k<count;++k){
                int j=candidates[k];
                int val=linear[j];
                for(int i:u.picks)val-=gram[i*m+j];
                priority[j]=val;
            }
            std::nth_element(candidates,candidates+96,candidates+count,
               [&](Id i,Id j){return priority[i]!=priority[j]?priority[i]>priority[j]:i<j;});
            count=96;
            std::sort(candidates,candidates+count);
        }
        auto start=winners.size();
        for(int a=0;a<count;++a){
            const Id i=candidates[a];
            const U x=atom[i],left=x&ones,right=threes&~x;
            for(int b=a+(mult[i]==1);b<count;++b){
                if(++work>2500000LL*scale)return;
                const Id j=candidates[b];
                const U y=atom[j];
                if((y&left)||(right&~y))continue;
                ++stats[4];
                const U low=u.r.a^x^y;
                const U high=(u.r.b&~(x|y))|(threes&(x^y))|four;
                const L wanted=(L(low)<<32)|high;
                for(int p=first[bucket(wanted,bits)];p!=NIL;p=pairs[p].next){
                    ++stats[5];
                    const Pair& v=pairs[p];
                    if(v.signature!=wanted)continue;
                    add({u.picks[0],u.picks[1],u.picks[2],u.picks[3],i,j,v.i,v.j},0);
                    if(winners.size()==24||winners.size()==start+1)return;
                }
            }
        }
    }
    std::vector<Node> beam() {
        Node base{};
        for(int i=0;i<n;++i){
            U q=U(1)<<i;
            if(obs[i]&1)base.r.a|=q;
            if(obs[i]&2)base.r.b|=q;
            if(obs[i]&4)base.r.c|=q;
            if(obs[i]&8)base.r.d|=q;
        }
        std::vector<Node> list(1,base),next;
        for(int h=0;h<4;++h){
            std::size_t width=h==3?12000*scale:3000*scale;
            next.clear();
            int cut=-2000000000;
            auto truncate=[&](){
                if(next.size()>width){
                    std::nth_element(next.begin(),next.begin()+width,next.end());
                    next.resize(width);
                    cut=next[0].score;
                    for(auto &u:next)cut=std::min(cut,u.score);
                }
            };
            for(auto &u:list){
                const U z=u.r.zero(),req=u.r.is(8-h);
                const int start=h?u.picks[h-1]:0;
                stats[0]+=m-start;
                for(int i=start;i<m;++i){
                    if((atom[i]&z)||(atom[i]&req)!=req)continue;
                    if(h>=mult[i] && u.picks[h-mult[i]]==i)continue;
                    int score=u.score+linear[i];
                    for(int z=0;z<h;++z)score-=gram[int(u.picks[z])*m+i];
                    if(score<cut)continue;
                    Node q=u;
                    q.score=score;
                    q.r=u.r.minus(atom[i]);
                    q.picks[h]=i;
                    next.push_back(q);
                }
                if(next.size()>=width*2)truncate();
            }
            truncate();
            if(next.empty())return {};
            list.swap(next);
        }
        std::sort(list.begin(),list.end());
        return list;
    }
    void improve(const Node &start,int rounds) {
        std::array<int,32> r{};
        for(int k=0;k<n;++k)r[k]=obs[k];
        std::array<int,1320> used{};
        auto alter=[&](int id,int delta){
            used[id]+=delta;
            for(U v=atom[id];v;v&=v-1)r[__builtin_ctz(v)]-=delta;
        };
        Answer p{};
        for(int k=0;k<4;++k){p[k]=start.picks[k];alter(p[k],1);}
        for(int pass=0;pass<=rounds;++pass){
            int changes=0;
            for(int k=pass?0:4;k<8;++k){
                if(pass)alter(p[k],-1);
                U plane[4]={};
                for(int j=0;j<n;++j)for(int i=0;i<4;++i)
                    if((r[j]+7)>>i&1)plane[i]|=U(1)<<j;
                int picked=-1,cost=100000;
                for(int j=0;j<m;++j){
                    if(used[j]>=mult[j])continue;
                    U t=atom[j];
                    int delta=15*pop(t)-2*pop(t&plane[0])-4*pop(t&plane[1])
                              -8*pop(t&plane[2])-16*pop(t&plane[3]);
                    if(delta<cost||(delta==cost && pass && j==p[k])){cost=delta;picked=j;}
                }
                stats[6]+=m;
                if(picked<0)return;
                if(!pass||p[k]!=picked)++changes;
                p[k]=picked;
                alter(picked,1);
            }
            ++stats[7];
            add(p,err(r,n));
            if(!changes||best==0)return;
        }
    }
    void run(){
        auto list=beam();
        stats[8]=list.size();
        if(list.empty())return;
        index();
        // Alternate high-ranked and spread-out four-atom starts.
        const int lim=std::min(int(list.size()),64*scale);
        for(int j=0;j<int(list.size());++j){
            finish(list[j]);
            if(work>2500000LL*scale || winners.size()==24)break;
            if(j<lim && j && list[j].picks!=list[j*list.size()/lim].picks){
                finish(list[j*list.size()/lim]);
                if(work>2500000LL*scale || winners.size()==24)break;
            }
        }
        stats[9]=work;
        if(best)for(int i=0;i<128*scale && i<int(list.size());++i){
            improve(list[i*list.size()/std::min(int(list.size()),128*scale)],5);
            if(!best)break;
        }
    }
};
}
extern "C" int sparse_search(int m,int n,int scale,const U *masks,const int* mult,const int* linear,
                             const int* gram,const int* y,std::int64_t* counts,int* out) {
    if(m<1||m>1320||n<1||n>30||scale<1||scale>10)return -1;
    Search s{};
    s.m=m;s.n=n;s.scale=scale;s.atom=masks;s.mult=mult;s.linear=linear;s.gram=gram;s.obs=y;s.stats=counts;
    s.run();
    counts[10]=s.best;
    for(const auto& v:s.winners)for(int k:v)*out++=k;
    return s.winners.size();
}
