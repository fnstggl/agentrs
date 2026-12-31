// Separate refinement arm. The original discrete challenger is unchanged.
#include "rival.cpp"

namespace {
using Vector = array<double,P>;
using Angles = array<Vector,2>;
struct Audit {
    uint64_t starts=0,steps=0,improved=0,rays=0,pairs=0,scans=0,singles=0,joint=0;
    uint64_t close=0,draws=0,inside=0,selected=0,graded=0,polished=0;
    double baseline,one,two,before,after,retained;
};
constexpr int H=2*P+1;
using Param = array<double,H>;
double residual(const Data& d,const Program& shape,const Param& w,double* diff,double (*J)[N]){
    for(int i=0;i<d.n;++i)diff[i]=w.back()-d.y[i]/SIG;
    if(J)std::fill_n(J[H-1],d.n,1.);
    for(int k=0;k<2;++k){
        const auto& t=d.t[slot(shape[k])];
        double u[N]{},v[N]{};
        for(int j=0;j<P;++j)for(int i=0;i<d.n;++i){
            u[i]+=w[k*P+j]*t.u[j][i];v[i]+=w[k*P+j]*t.v[j][i];
        }
        for(int i=0;i<d.n;++i)diff[i]+=(u[i]*u[i]+v[i]*v[i])/SIG;
        if(J)for(int j=0;j<P;++j)for(int i=0;i<d.n;++i){
            J[k*P+j][i]=2*(u[i]*t.u[j][i]+v[i]*t.v[j][i])/SIG;
        }
    }
    double value=0;
    for(int i=0;i<d.n;++i)value+=diff[i]*diff[i];
    return value;
}
Param relax(const Data& d,const Fit& f,Audit& bill){
    ++bill.starts;
    Param z;
    for(int k=0;k<2;++k)for(int j=0;j<P;++j)z[k*P+j]=std::sqrt(f.a[k])*f.p[k].w[j];
    z.back()=f.a[2]/SIG;
    double damp=.06;
    for(int step=0;step<18;++step){
        ++bill.steps;
        double jac[H][N],diff[N];
        double loss=residual(d,f.p,z,diff,jac);
        double L[H][H]{},rhs[H]{};
        // Cholesky solve for damped, jointly moving effective loadings.
        for(int a=0;a<H;++a){
            double v=0;
            for(int i=0;i<d.n;++i)v-=diff[i]*jac[a][i];
            for(int b=0;b<=a;++b){
                double u=a==b?damp:0;
                for(int i=0;i<d.n;++i)u+=jac[a][i]*jac[b][i];
                for(int c=0;c<b;++c)u-=L[a][c]*L[b][c];
                if(b==a)L[a][b]=std::sqrt(std::max(1.e-12,u));
                else L[a][b]=u/L[b][b];
            }
            for(int b=0;b<a;++b)v-=rhs[b]*L[a][b];
            rhs[a]=v/L[a][a];
        }
        Param trial;
        for(int a=H-1;a>=0;--a){
            for(int b=a+1;b<H;++b)rhs[a]-=L[b][a]*rhs[b];
            rhs[a]/=L[a][a];
            double limit=a==H-1?1.5:8*std::sqrt(1.35);
            trial[a]=std::clamp(z[a]+rhs[a],-limit,limit);
        }
        double alt=residual(d,f.p,trial,diff,nullptr);
        if(alt<loss){++bill.improved;z=trial;damp=std::max(damp*.25,1.e-5);}
        else damp=std::min(damp*6.,1.e7);
        if(std::abs(alt-loss)<1.e-8*(1+loss))break;
    }
    return z;
}

vector<Vec> quantize(const Vector& v){
    double l=1/std::sqrt(1.35),h=1/std::sqrt(.65);
    vector<double> ends{l,h};
    for(double w:v)if(w!=0)for(int j=0;j<8;++j){
        double x=(j+.5)/std::abs(w);
        if(l<x && x<h)ends.push_back(x);
    }
    std::sort(ends.begin(),ends.end());
    vector<Vec> out;
    auto emit=[&](double scale){
        Vec q;
        for(int i=0;i<P;++i)q[i]=std::clamp(int(std::round(v[i]*scale)),-8,8);
        if(out.empty() || q!=out.back())out.push_back(q);
    };
    emit(l);
    for(size_t j=1;j<ends.size();++j)emit(.5*(ends[j-1]+ends[j]));
    emit(h);return out;
}
constexpr int LIMIT=160;
void cross(const Data& d,const Fit& f,const Param& z,double radians,Beam& best,Audit& bill){
    Vector a,b;
    for(int j=0;j<P;++j){
        a[j]=z[j]*std::cos(radians)+z[P+j]*std::sin(radians);
        b[j]=z[P+j]*std::cos(radians)-z[j]*std::sin(radians);
    }
    auto first=quantize(a),second=quantize(b);
    bill.rays+=first.size()+second.size();
    vector<Signal> Y(second.size());
    for(size_t j=0;j<second.size();++j)Y[j].build(d.t[slot(f.p[1])],second[j],d.n);
    for(auto& w:first){
        Signal X;X.build(d.t[slot(f.p[0])],w,d.n);
        for(size_t j=0;j<second.size();++j){
            ++bill.pairs;
            Moment stats;stats.read(d,X.f,Y[j].f);
            Fit v=f;
            v.p[0].w=w;v.p[1].w=second[j];
            v.loss=stats.profile(v.a);
            keep(best,v,LIMIT);
        }
    }
}

// Search all single replacements, then all pairs of simultaneous unit changes.
// Updating two entries jointly allows collinear excitations to compensate.
void neighbors(const Data& d,const Fit& old,Beam& best,Audit& bill,bool diagnostic){
    ++bill.scans;
    Signal z[2];
    for(int k=0;k<2;++k)z[k].build(d.t[slot(old.p[k])],old.p[k].w,d.n);
    auto attempt=[&](int ix,int dx,int iy,int dy){
        int k=ix/P,j=ix%P,l=iy/P,r=iy%P;
        Fit v=old;
        v.p[k].w[j]+=dx;
        v.p[l].w[r]+=dy;
        if(std::abs(v.p[k].w[j])>8 || std::abs(v.p[l].w[r])>8)return;
        double left[N],right[N];
        const auto& a=d.t[slot(v.p[k])];
        const auto& b=d.t[slot(v.p[l])];
        auto sq=[](double w){return w*w;};
        if(k==l){
            for(int i=0;i<d.n;++i){
                left[i]=sq(z[k].u[i]+dx*a.u[j][i]+dy*a.u[r][i])
                       +sq(z[k].v[i]+dx*a.v[j][i]+dy*a.v[r][i]);
            }
        }else{
            for(int i=0;i<d.n;++i){
                left[i]=sq(z[k].u[i]+dx*a.u[j][i])+sq(z[k].v[i]+dx*a.v[j][i]);
                right[i]=sq(z[l].u[i]+dy*b.u[r][i])+sq(z[l].v[i]+dy*b.v[r][i]);
            }
        }
        Moment stats;
        if(k==l)stats.read(d,k?z[0].f:left,k?left:z[1].f);
        else stats.read(d,left,right);
        v.loss=stats.profile(v.a);
        if(dy)++bill.joint;else ++bill.singles;
        if(diagnostic){
            double& q=dy?bill.two:bill.one;
            q=std::min(q,v.loss);
        }
        keep(best,v,LIMIT);
    };
    for(int i=0;i<2*P;++i){
        int w=old.p[i/P].w[i%P];
        for(int q=-8;q<=8;++q)if(q!=w)attempt(i,q-w,i,0);
        for(int j=i+1;j<2*P;++j)for(int a:{-1,1})for(int b:{-1,1})attempt(i,a,j,b);
    }
}
void sharpen(Search& v,Beam& best,Audit& bill){
    bill.baseline=bill.one=bill.two=v.map.loss;
    keep(best,v.map,LIMIT);
    if(v.groups.empty()){bill.before=bill.after=bill.baseline;return;}
    neighbors(v.d,v.map,best,bill,true);
    int groups=v.groups.size();
    for(int j=0;j<groups;++j){
        auto& g=v.groups[j];
        int starts=j<3?4:j<7?2:1;
        for(int k=0;k<std::min(starts,int(g.pool.size()));++k){
            auto& seed=g.pool[k];
            keep(best,seed,LIMIT);
            Param z=relax(v.d,seed,bill);
            // With no delayed path, orthogonal rotations preserve fitted traces.
            int rot=seed.p[0].mode==0 && j<3?12:1;
            for(int r=0;r<rot;++r)cross(v.d,seed,z,1.5707963267948966*r/rot,best,bill);
        }
    }
    bill.before=best[0].loss;
    vector<double> done{v.map.loss};
    for(int j=0;j<14;++j){
        auto it=std::find_if(best.begin(),best.end(),[&](const Fit& f){
            return std::find(done.begin(),done.end(),f.loss)==done.end();});
        if(it==best.end())break;
        auto f=*it;
        done.push_back(f.loss);
        neighbors(v.d,f,best,bill,false);
    }
    v.map=v.choice=best.front();
    bill.after=v.map.loss;
}
// Weight a finite bank by an importance integral over the three hardware gains.
// One Cholesky factor per candidate. Proposal is the normal likelihood shape
// centered at the box-constrained optimum, retaining only feasible draws.
struct Weighted { int id; Gains gains; double cumulative; };
void project(Search& v,const Beam& pool,Audit& bill){
    if(v.groups.empty())return;
    const Data& d=v.d;
    vector<Weighted> weighted;
    double mass=0,squares=0;
    Random rand;rand.state=48059829;
    array<Gains,128> noise;
    for(auto& g:noise)for(auto& z:g)z=rand.normal();
    for(int key=0;key<int(pool.size());++key){
        const Fit& f=pool[key];
        if(f.loss>pool.front().loss+20)break;
        ++bill.close;
        Signal a,b;
        a.build(d.t[slot(f.p[0])],f.p[0].w,d.n);
        b.build(d.t[slot(f.p[1])],f.p[1].w,d.n);
        Moment m;m.read(d,a.f,b.f);
        double mat[3][3]={{m.ff,m.fg,m.f},{m.fg,m.gg,m.g},{m.f,m.g,m.n}};
        double linear[3]={m.yf,m.yg,m.y};
        double L[3][3]{};
        bool singular=false;
        for(int j=0;j<3 && !singular;++j){
            for(int q=0;q<3;++q)linear[j]-=mat[j][q]*f.a[q];
            for(int k=0;k<=j;++k){
                double z=mat[j][k];
                for(int t=0;t<k;++t)z-=L[j][t]*L[k][t];
                if(k==j){
                    if(z<1.e-10){singular=true;break;}
                    L[j][k]=std::sqrt(z);
                }else L[j][k]=z/L[k][k];
            }
        }
        if(singular)continue;
        // Relative structural masses: static has one arrangement, Window six,
        // Motion twelve. On a fully isolated history Window covers both laws.
        int mode=f.p[0].mode;
        double prior=mode==0?12:(v.work.isolated?4:(mode==1?2:1));
        double strength=prior*std::exp(pool.front().loss-f.loss)/(L[0][0]*L[1][1]*L[2][2]);
        double before=mass;
        for(auto& z:noise)for(int s:{1,-1}){
            ++bill.draws;
            Gains h,delta;
            double shift=0.;
            for(int j=2;j>=0;--j){
                double w=SIG*s*z[j];
                for(int k=j+1;k<3;++k)w-=L[k][j]*delta[k];
                delta[j]=w/L[j][j];
                h[j]=f.a[j]+delta[j];
                shift+=delta[j]*linear[j]/(SIG*SIG);
            }
            if(h[0]<.65 || h[0]>1.35 || h[1]<.65 || h[1]>1.35 || std::abs(h[2])>240)continue;
            ++bill.inside;
            mass+=strength*std::exp(std::min(shift,0.));
            weighted.push_back({key,h,mass});
        }
        squares+=(mass-before)*(mass-before);
    }
    if(!mass || !squares)return;
    bill.retained=mass*mass/squares;
    Random independent;independent.state=200423139;
    Sandbox panel(independent);
    Posterior post;
    constexpr int DRAWS=512;
    size_t cursor=0;
    for(int j=0;j<DRAWS;++j){
        double u=(.5+j)*mass/DRAWS;
        while(cursor+1<weighted.size() && weighted[cursor].cumulative<u)++cursor;
        auto& r=weighted[cursor];
        Fit sample=pool[r.id];
        sample.a=r.gains;
        post.add(sample,panel);
        if(v.work.isolated){
            post.add(sample,panel);
            if(sample.p[0].mode==1){sample.p[0].mode=2;sample.p[1].mode=3;}
            post.add(sample,panel);
            std::swap(sample.p[0].mode,sample.p[1].mode);
            post.add(sample,panel);
        }
    }
    post.compile();
    bill.selected=post.obs.size();
    auto utility=[&](Fit& f){
        ++bill.graded;
        Signal a,b;
        a.build(d.t[slot(f.p[0])],f.p[0].w,d.n);
        b.build(d.t[slot(f.p[1])],f.p[1].w,d.n);
        Moment m;m.read(d,a.f,b.f);
        Gains w;
        if(!m.unconstrained(w))return false;
        Panel x,y;
        panel.project(f.p[0],x);panel.project(f.p[1],y);
        f.loss=-post.score(x,y,w);
        return true;
    };
    Beam finalists;
    for(auto f:pool)if(utility(f))keep(finalists,f,6);
    if(finalists.empty())return;
    auto best=finalists.front();
    for(auto f:finalists){
        for(int pass=0;pass<3;++pass){
            bool changed=false;
            for(int j=0;j<2*P;++j){
                Fit improved=f;
                for(int dx:{-2,-1,1,2}){
                    Fit q=f;
                    int& w=q.p[j/P].w[j%P];w+=dx;
                    if(std::abs(w)>8)continue;
                    ++bill.polished;
                    if(utility(q) && q.loss<improved.loss-1.e-10)improved=q;
                }
                if(better(improved,f)){changed=true;f=improved;}
            }
            if(!changed)break;
        }
        if(better(f,best))best=f;
    }
    Chain candidate;candidate.init(d,best.p,v.work);
    v.choice=candidate.fit;
}
}
extern "C" int intensity_refit(int n,const int* x,const double* y,int* result,double* summary,uint64_t* counts){
    if(n!=128 && n!=256)return 1;
    for(int i=0;i<n;++i){
        if(x[i]<0 || x[i]>4096 || !std::isfinite(y[i]))return 2;
        if((i<15 && x[i]!=0) || (i==15 && x[i]!=4096))return 3;
    }
    Search v;Audit bill{};Beam pool;
    explore(v,n,x,y);
    sharpen(v,pool,bill);
    project(v,pool,bill);
    export_program(result,v.map.p);export_program(result+28,v.choice.p);
    int i=0;
    for(double z:{v.sign,v.keepfit.loss,bill.baseline,bill.one,bill.two,bill.before,bill.after,v.choice.loss,bill.retained})summary[i++]=z;
    auto& c=v.work;
    i=0;for(auto a:{c.restarts,c.sweeps,c.sites,c.retained,c.proposals,c.profiles,c.families,c.static_control,c.isolated,
        bill.starts,bill.steps,bill.improved,bill.rays,bill.pairs,bill.scans,bill.singles,bill.joint,
        bill.close,bill.draws,bill.inside,bill.selected,bill.graded,bill.polished})counts[i++]=a;
    return 0;
}
