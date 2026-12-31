// Active information design over sampled partitions. No host dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
namespace {
using Byte=uint8_t;
using Word=array<int,10>;
using Row=array<Byte,36>;
using RNG=mt19937;

inline int pick(RNG& r,int n){return int((uint64_t(r())*n)>>32);}
inline int fee(int x){
    int t=abs(x);
    return t==0?0:32-__builtin_clz(t);
}
struct Trial {
    int ch[24],v[24],n;
    Trial(const int* src,int width):n(width){
        for(int j=0;j<n;j++){ ch[j]=src[j]>>4;v[j]=src[j]&15; }
    }
    template<bool T>
    int total(const Row& row) const {
        int last[6]={},before[6]={};
        int z=0;
        for(int j=0;j<n;j++){
            const int i=row[ch[j]];
            int u=last[i];
            z+=fee(v[j]-u-(T?u-before[i]:0));
            if(T)before[i]=u;
            last[i]=v[j];
        }
        return z;
    }
};

template<bool T>
double score(const Word& w,const Row *rows,int n,const double *weights){
    Trial trial(w.data(),10);
    double counts[51]={};
    if(weights){
        for(int j=0;j<n;j++)counts[trial.total<T>(rows[j])]+=weights[j];
    }else{
        for(int j=0;j<n;j++)counts[trial.total<T>(rows[j])]+=1.;
    }
    double s=0;
    for(double v:counts)if(v>0){
        double p=weights?v:v/n;
        s-=p*log2(p);
    }
    return s;
}

struct Generator {
    RNG gen;
    int width;
    const Row* sample;
    int ns;
    array<int,36> variation{};
    bool hot[36]={};
    Generator(int m,const Row* s,int n,int seed):gen(seed),width(m),sample(s),ns(n){
        for(int i=0;i<m;i++){
            for(int j=0;j<i;j++){
                int k=0;
                for(int q=0;q<ns;q++)k+=s[q][i]==s[q][j];
                if(k && k<ns)hot[i]=hot[j]=true;
                variation[i]+=k*(ns-k);
                variation[j]+=k*(ns-k);
            }
        }
    }
    int select(int style){
        int i=pick(gen,width);
        if(style==1)return width-1-pick(gen,min(width,10));
        int k=style==2?3:style==3?10:1;
        for(int j=1;j<k;j++){
            int h=pick(gen,width);
            if(variation[h]>variation[i])i=h;
        }
        return i;
    }
    int value(int style){
        constexpr static int bias[]={0,0,0,1,2,3,4,7,8,9,12,14,15,15,15,15};
        int a=pick(gen,16);
        if(style==0)return a;
        if(style==1)return bias[a];
        return a<6?0:a>9?15:pick(gen,16);
    }
    Word create(){
        Word w{};
        uint64_t used=0;
        int u=0;
        auto insert=[&](int c){
            if((used>>c)&1)return;
            w[u++]=c;
            used|=1ull<<c;
        };
        int style=pick(gen,7);
        if(style>=4){
            const Row& row=sample[pick(gen,ns)];
            int best[6]={-1,-1,-1,-1,-1,-1};
            int start=pick(gen,width);
            for(int k=0;k<width;k++){
                int i=(k+start)%width,b=row[i];
                if(best[b]==-1||(style==4 && variation[i]<variation[best[b]]))best[b]=i;
            }
            for(int i:best)if(i>=0)insert(i);
        }
        if(style==5 || style==6 || style==2){
            int begin=pick(gen,width);
            for(int j=0;j<width && u<10;j++){
                int c=(begin+j)%width;
                if(hot[c] && (style!=6 || pick(gen,3)))insert(c);
            }
        }
        int choice=style<=3?style:pick(gen,4);
        for(int j=0;j<24 && u<10;j++)insert(select(choice));
        int begin=pick(gen,width);
        for(int j=0;j<width && u<10;j++)insert((begin+j)%width);
        while(u<10){w[u]=pick(gen,width);u++;}
        int mix=pick(gen,3);
        for(int i=0;i<10;i++){
            if(i>0)swap(w[i],w[pick(gen,i+1)]);
        }
        for(int& z:w)z=z*16+value(mix);
        return w;
    }
    Word mutate(Word w){
        int changes=1+(pick(gen,5)==0?2:0);
        for(int j=0;j<changes;j++){
            int u=pick(gen,10),v=pick(gen,10);
            switch(pick(gen,7)){
                case 0:swap(w[u],w[v]);break;
                case 1:w[u]=16*select(pick(gen,4))+w[u]%16;break;
                case 2:w[u]=16*(w[u]/16)+w[v]%16;break;
                case 3:w[u]=16*select(pick(gen,4))+value(1);break;
                default:w[u]=16*(w[u]/16)+value(pick(gen,3));
            }
        }
        return w;
    }
};

template<bool T>
void acquire(const Row *sample,int ns,int known,const Row* rows,int n,const double* prob,
             int seed,int* output,int64_t* work){
    constexpr int elite=16;
    Generator g(known,sample,ns,seed);
    using Pair=pair<double,Word>;
    vector<Pair> best;
    int count=0,unchanged=0,dups=0;
    auto offer=[&](const Word& w){
        count++;
        double s=score<T>(w,sample,ns,nullptr);
        if(best.size()==elite && s<=best.back().first)return;
        for(auto& p:best)if(w==p.second){dups++;return;}
        auto where=lower_bound(best.begin(),best.end(),Pair{s,w},greater<Pair>());
        best.insert(where,{s,w});
        if(best.size()>elite)best.pop_back();
    };
    int starts=ns<32?512:1536;
    for(int j=0;j<starts;j++)offer(g.create());
    int trials=ns<32?512:2048;
    for(int j=0;j<trials;j++){
        Word orig=best[pick(g.gen,int(best.size()))].second;
        Word w=g.mutate(orig);
        unchanged+=w==orig;
        offer(w);
    }
    double highest=-1;
    for(auto& b:best){
        double s=score<T>(b.second,rows,n,prob);
        if(s>highest){
            highest=s;
            copy(b.second.begin(),b.second.end(),output);
        }
    }
    work[0]=starts;work[1]=trials;work[2]=unchanged;work[3]=dups;
    work[4]=best.size();work[5]=int64_t(count)*ns+int64_t(best.size())*n;
    work[6]=int64_t(known)*(known-1)/2*ns;
}

template<bool T>
void select_model(const Row *rows,int n,const int* words,const int* lengths,int m,
                  Row *out,int64_t* work,const int *constraints,const int *counts,int nobs){
    vector<Trial> tests;
    for(int i=0;i<m;i++)tests.emplace_back(words+24*i,lengths[i]);
    vector<array<int,121>> frequencies(m);
    for(int i=0;i<n;i++)for(int j=0;j<m;j++)
        frequencies[j][tests[j].total<T>(rows[i])]++;
    int assessed=0;
    auto utility=[&](const Row& row){
        int score=0;assessed++;
        for(int j=0;j<m;j++)score+=frequencies[j][tests[j].total<T>(row)];
        return score;
    };
    int best=-1;
    for(int i=0;i<n;i++){
        int s=utility(rows[i]);
        if(s>best){*out=rows[i];best=s;}
    }
    vector<Trial> check;
    for(int i=0;i<nobs;i++)check.emplace_back(constraints+i*11+1,constraints[i*11]);
    int base=best,accepted=0,tested=0,constraint_calls=0,rejected=0;
    for(int j=0;j<8;j++){
        Row x=*out,choice=*out;
        for(int a=0;a<36;a++)for(int b=0;b<a;b++)if(x[a]!=x[b]){
            swap(x[a],x[b]);
            tested++;
            int i=0;
            for(;i<nobs;i++){
                constraint_calls++;
                if(2*check[i].total<T>(x)+check[i].n!=counts[i])break;
            }
            if(i==nobs){
                int s=utility(x);
                if(s>best){best=s;choice=x;}
            }else rejected++;
            swap(x[a],x[b]);
        }
        if(choice==*out)break;
        *out=choice;
        accepted++;
    }
    work[5]=tested;work[6]=constraint_calls;work[7]=rejected;
    work[0]=assessed;work[1]=accepted;work[2]=int64_t(assessed+n)*m;work[3]=base;work[4]=best;
}
}

extern "C" void bitcost_buy(int trend,const Row* sample,int ns,int known,const Row* rows,int n,
                            const double* prob,int seed,int* out,int64_t* bill){
    (trend?acquire<true>:acquire<false>)(sample,ns,known,rows,n,prob,seed,out,bill);
}
extern "C" void bitcost_pick(int trend,const Row* rows,int n,const int* words,const int* lengths,
                             int m,Row* out,int64_t* bill,const int* constraint,const int* counts,int nobs){
    (trend?select_model<true>:select_model<false>)(rows,n,words,lengths,m,out,bill,constraint,counts,nobs);
}
extern "C" void bitcost_filter(int trend,const Row* rows,int n,const int* word,int width,int* out){
    Trial t(word,width);
    for(int j=0;j<n;j++)
        out[j]=2*(trend?t.total<true>(rows[j]):t.total<false>(rows[j]))+width;
}
