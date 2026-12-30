#include "grow.cpp"
// Identical trials and random stream. Compare the current lower bound to
// the complete worst retained fit. Skip identical evidence only after
// charging a full trace and multiplicity. Never score an incomplete arrival.
struct Packet{
    const int *data;
    int count;
    int weight;
};
struct Set{
    vector<Packet> rows;
    Set(const int *data,int n,int len){
        for(int i=0;i<n;i++){
            auto d=data+2*len*i;
            bool hit=false;
            for(auto &q:rows) if(equal(d,d+2*len,q.data)){
                q.weight++;
                hit=true;
                break;
            }
            if(!hit)rows.push_back({d,len,1});
        }
        // Place the least frequent traces first on ties and score on actual
        // measured variability. Only already purchased readings enter here.
        auto variation=[](const Packet& q){
            int v=0;
            for(int j=1;j<q.count;j++)
                v+=abs(q.data[2*j+1]-q.data[2*j-1]);
            return v;
        };
        stable_sort(rows.begin(),rows.end(),[&](const Packet& a,const Packet& b){
            return variation(a)>variation(b);
        });
    }
    bool accept(Fit &f,const Beam &beam,int &cost,int cap,int *stats) const {
        bool full=beam.b.size()==S;
        int w[2]{},d[2]{};
        for(auto &q:rows){
            int a[2*L]={0,0,1,4,8};
            auto data=q.data;
            for(int j=0;j<q.count;j++){
                if(cost>=cap){stats[15]++;return false;}
                int z=f.tick(a,*data++),t=*data++;
                cost++;
                w[0]+=(z!=t)*q.weight; w[1]+=(8-z!=t)*q.weight;
                d[0]+=abs(z-t)*q.weight;d[1]+=abs(8-z-t)*q.weight;
            }
            if(full){
                f.loss=min(2*w[0]+d[0],2*w[1]+d[1]);
                // Ties with the last are inserted after it by upper_bound.
                if(!(f<beam.b.back())){stats[13]++;return false;}
            }
        }
        int k=(d[1]+2*w[1]<d[0]+2*w[0]);
        f.loss=2*w[k]+d[k];f.wrong=w[k];f.sign=1-2*k;
        return true;
    }
};
extern "C" int race(int *input,int keep,int *data,int n,int steps,int trials,unsigned seed,
                     double *w,int *out,int *meta,int *stats,int cap){
    Beam beam;
    Rng r(seed);
    Set tape(data,n,steps);
    int cost=0;
    for(int it=0;it<trials&&cost<cap;it++){
        Fit f;
        int kind=5;
        if(it<keep)copy_n(input+W*it,W,f.g.begin());
        else if(it==0){
            f.g=random_g(r);f.g[W-3]=2;f.g[W-2]=0;f.g[W-1]=1;
        }else if(it<S||r.pick(20)==0)f.g=random_g(r);
        else{
            int count=beam.b.size();
            auto &p=beam.b[min(r.pick(count),r.pick(count))];
            int row=2*(p.mem!=0)+(p.used>3);
            double u=r.unit();kind=0;
            while(kind<4&&u>w[5*row+kind]){u-=w[5*row+kind];kind++;}
            f.g=edit(p,kind,r,beam.b[r.pick(count)]);
        }
        f.trace();
        stats[kind]++;
        bool duplicate=false;
        for(auto &p:beam.b) if(f.g==p.g){duplicate=true;break;}
        if(duplicate){stats[12]++;continue;}
        if(!tape.accept(f,beam,cost,cap,stats)) continue;
        if(!beam.b.empty()&&f.loss<beam.b[0].loss)stats[6+kind]++;
        beam.add(f);
    }
    stats[14]=cost;
    int i=0;
    for(auto &p:beam.b){
        copy(p.g.begin(),p.g.end(),out+i*W);
        int info[]={p.loss,p.wrong,p.used,p.mem,p.sign};
        copy_n(info,5,meta+i*5);i++;
    }
    return i;
}
