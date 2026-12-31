// Enumerate six free sizes and compare exact counts with independent FIFO and
// move-to-newest replay. The other 14 names do not occur and are pinned.
#include "rival.cpp"
#include <iostream>
#include <cassert>
#include <random>
#include <deque>

int mask(int mode, const Sizes &sizes, int c, const int *word){
    std::deque<int> items;
    int output=0;
    for(int i=0;i<16;++i){
        int x=word[i];
        auto position=std::find(items.begin(),items.end(),x);
        if(position!=items.end()){
            output|=1<<i;
            if(mode==2)continue;
            items.erase(position);
        }
        items.push_back(x);
        int total=0;
        for(int q:items) total+=sizes[q];
        while(total>c){
            total-=sizes[items.front()];
            items.pop_front();
        }
    }
    return output;
}
int main(){
    std::mt19937 rng(13713);
    long long checks=0;
    for(int mode:{2,3}){
        Sizes target={4,6,4,8,5,7};
        U work[counters]{};
        System s(mode,work);
        int x[12][16]{}, y[12][16]{}, response[12]{};
        for(int j=0;j<12;++j){
            for(int &k:x[j])k=rng()%6;
            response[j]=mask(mode,target,16+rng()%3,x[j]);
            for(int k=0;k<16;++k)y[j][k]=1^((response[j]>>k)&1);
            s.observe(x[j],y[j],1);
        }
        assert(s.ready());
        for(int i=6;i<20;i++)s.start.left[i]=s.start.right[i]=4;
        int limit=100000;
        Patients full;
        assert(s.enumerate(s.start,full,limit));
        std::sort(full.begin(),full.end(),[](auto &a,auto &b){return a.sz<b.sz;});
        unsigned int tally=0;
        U weight=0;
        for(int n=0;n<15625;++n){
            Sizes sizes;
            sizes.fill(4);
            int code=n;
            for(int k=5;k>=0;--k){sizes[k]+=code%5;code/=5;}
            U value=1;
            for(int j=0;j<12;++j){
                int count=0;
                for(int cap=16;cap<=18;++cap)
                    count+=mask(mode,sizes,cap,x[j])==response[j];
                checks+=3;
                value*=count;
            }
            assert(value==s.mass(sizes));
            if(value){
                assert(tally<full.size()&&sizes==full[tally].sz&&value==U(full[tally].p));
                weight+=value;
                ++tally;
            }
        }
        assert(tally==full.size()&&tally);
        std::cout << mode << " " << tally << " " << weight << "\n";
    }
    std::cout << "traces " << checks << "\n";
}
