// Exact conditional enumeration within two-bench rebindings.
#include "guided.cpp"
namespace {
struct BlockMove{
    Factory& f;
    Aid& a;
    double weight;
    vector<Program> starts;
    int rounds=0,offers=0,multi=0,triples=0,accepted=0,changed=0,more=0,blocked=0;
    int attempts=0;
    array<int,8> example{};
    BlockMove(Factory& s,Aid& prior,double tilt): f(s),a(prior),weight(tilt){}
    void load(int count,const int* code){
        for(int i=0;i<count;i++,code+=26){
            Row e;
            Bits seen=0;
            for(int j=0;j<N;j++){
                int v=e[j]=code[2+j];
                if(v<0||v>=D||((seen>>v)&1))throw runtime_error("parent");
                seen|=1ULL<<v;
            }
            if((code[0]!=Reserve&&code[0]!=Fill)||code[1]<0)throw runtime_error("law");
            int current=f.pool.best;
            f.pool.best=1000000;
            f.pool.add(e,code[0],code[1]);
            f.pool.best=min(f.pool.best,current);
        }
        if(int(f.pool.saved.size())!=count)throw runtime_error("duplicate");
        starts=f.pool.saved;
    }
    template<bool fill>void step(Objective& obj,Program& current,int ab,double heat){
        rounds++;
        int x=geo.a[ab],y=geo.b[ab];
        array<unsigned,10> members{};
        Row opposite{};
        unsigned mask=0;
        for(int i=0;i<N;i++){
            int v=current.e[i];
            if(v==ab)continue;
            int u=geo.a[v],w=geo.b[v];
            if(u!=x&&u!=y)swap(u,w);
            if(u==x||u==y){
                if(w==x||w==y)throw runtime_error("self");
                mask|=1u<<w;
                members[w]|=1u<<i;
                opposite[i]=geo.label[u^x^y][w];
            }
        }
        if(mask)mask&=mask-1;
        if(!mask){blocked++;return;}
        Program point[128];
        int h=1,best=0;
        point[0]=current;
        double gain[128]={};
        double before=a.total(current)*N*.5;
        int edits[128]={};
        for(unsigned s=mask;s;s=(s-1)&mask){
            auto& p=point[h];
            p=current;
            for(unsigned z=s;z;z&=z-1){
                unsigned tasks=members[__builtin_ctz(z)];
                for(;tasks;tasks&=tasks-1){
                    int i=__builtin_ctz(tasks);
                    p.e[i]=opposite[i];
                    edits[h]++;
                }
            }
            offers++;
            multi+=edits[h]>=2;
            triples+=edits[h]>=3;
            p.energy=obj.value<fill>(p.e);
            if(p.energy<point[best].energy)best=h;
            gain[h]=weight*(a.total(p)*N*.5-before);
            h++;
        }
        double a1=0,a2=0,prob[128],bare[128];
        for(int i=0;i<h;i++){
            a2+=bare[i]=exp((point[best].energy-point[i].energy)/heat);
            a1+=prob[i]=bare[i]*exp(gain[i]);
        }
        double u=f.rng.u(),v=u*a1,w=u*a2;
        int chosen=0,off=0;
        for(int j=0;j<h;j++)if((v-=prob[j])<0){chosen=j;break;}
        for(int j=0;j<h;j++)if((w-=bare[j])<0){off=j;break;}
        changed+=chosen!=off;
        accepted+=chosen!=0;
        more+=edits[chosen]>=2;
        if(edits[best]>1&&point[best].energy<current.energy&&
           current.energy-point[best].energy>example[4]-example[5]){
            example={rounds,x,y,edits[best],current.energy,point[best].energy,h,edits[chosen]};
        }
        for(int i:{best,chosen}){
            f.pool.add(point[i].e,point[i].mode,point[i].energy);
            attempts++;
        }
        current=point[chosen];
    }
    template<bool fill>void run(Objective& obj,Program p){
        if(obj.value<fill>(p.e)!=p.energy)throw runtime_error("parent objective");
        array<int,D> order;
        iota(order.begin(),order.end(),0);
        for(double heat:{.65,.30,.09}){
            f.rng.permute(order,D);
            for(int pair:order)step<fill>(obj,p,pair,heat);
            f.pool.trim(72);
        }
    }
    string solve(){
        Objective forest(f.d,f.meter,Reserve),room(f.d,f.meter,Fill);
        for(int i=0;i<int(starts.size())&&i<6;i++){
            auto p=starts[i];
            if(p.mode==Reserve)run<false>(forest,p);
            else run<true>(room,p);
        }
        int main=f.representative();
        ostringstream out;
        out<<setprecision(17)<<"{\"chosen\":";
        serialize(out,f.pool.saved[main]);
        out<<",\"work\":{\"main\":"<<main<<",\"best\":"<<f.pool.best
           <<",\"fits\":"<<f.pool.seen.size()<<",\"tape\":"<<f.rng.z
           <<",\"search\":{"<<f.meter.report()<<"},\"example_switch\":[";
        for(int i=0;i<8;i++){if(i)out<<',';out<<example[i];}
        out<<"],\"blocks\":"<<rounds<<",\"blocked\":"<<blocked<<",\"offers\":"<<offers
           <<",\"multi\":"<<multi<<",\"triple\":"<<triples<<",\"accepted\":"<<accepted
           <<",\"more\":"<<more<<",\"changed\":"<<changed<<",\"attempts\":"<<attempts<<',';
        a.output(out,f.pool);
        out<<"}}";
        return out.str();
    }
};
}
extern "C" int exchange_bank(int n,const int* x,const int* y,int count,const int* code,
                            const double* values,double tilt,char* text,int length){
    try{
        if(n<2||n>32||count<1||count>72||tilt<0||tilt>1)return 1;
        for(int i=0;i<n*W;i++)if(x[i]<0||x[i]>24||y[i]<0||y[i]>1)return 2;
        for(int i=0;i<N*N;i++)if(!isfinite(values[i])||abs(values[i])>2.51)return 3;
        Aid prior{values,tilt,false};
        Factory f(n,x,y,false,{0,0,0});
        f.rng.z=9394700011ULL+n;
        BlockMove op(f,prior,tilt);
        op.load(count,code);
        auto s=op.solve();
        if(int(s.size())>=length)return 4;
        copy(s.begin(),s.end(),text);text[s.size()]=0;
        return 0;
    }catch(const exception& e){snprintf(text,length,"%s",e.what());return 5;}
}
