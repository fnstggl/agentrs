// Fresh proposal intervention. Compile as a separate library, with the frozen
// search.cpp adjacent. The baseline translation unit is never modified.
#include "search.cpp"
#include <unordered_map>

namespace {
enum Field {FIRST, ERROR, SIGN, SCORED, DUP, EXISTING, SELECTED, LAST, ARCHIVED, FIELDS};

struct Seeded : Solver {
    using Solver::Solver;
    vector<Tree> seeds;
    unordered_map<uint64_t,int> first;
    int64_t *trace;

    int64_t& field(int i, Field name) {return trace[i*FIELDS+name];}
    int64_t bit() const {return int64_t(1)<<island;}

    bool load(int count,const int *p,int64_t *out) {
        trace=out;
        for(int i=0;i<count;++i,p+=MAX+1) {
            int need=1;
            Tree t;
            if(p[0]<1 || p[0]>MAX)return false;
            for(int j=1;j<=p[0];++j) {
                int op=p[j];
                if(op<0 || op>HIGH3 || need<=0)return false;
                t.put(op);
                need+=op<V?-1:op<LAG?1:0;
            }
            if(need || !Shape(t).valid())return false;
            seeds.push_back(t);
            fill(out+i*FIELDS,out+(i+1)*FIELDS,0);
            field(i,FIRST)=first.emplace(t.key(),i).first->second;
            field(i,ERROR)=-1;
        }
        return true;
    }

    // Record exact syntax, never equality of responses used for diversity pruning.
    void mark(const vector<Result>& list,Field tag) {
        if(first.empty())return;
        for(const auto& r:list) {
            auto it=first.find(r.tree.key());
            if(it==first.end())continue;
            int i=it->second;
            field(i,tag)|=(tag==ARCHIVED?1:bit());
            field(i,ERROR)=r.error;
            field(i,SIGN)=r.sign;
        }
    }

    void inject(int i) {
        auto evaluated=work[EVALUATED],duplicate=work[DUPLICATE];
        inspect(seeds[i],MERGED);
        // These proposals have their own source counter in the wrapper.
        --work[MERGED];
        if(work[EVALUATED]>evaluated) {
            field(i,SCORED)|=bit();
            field(i,ERROR)=pool.back().error;
            field(i,SIGN)=pool.back().sign;
        } else if(work[DUPLICATE]>duplicate)field(i,DUP)|=bit();
    }

    // The two nonvirtual orchestration loops are reproduced with the hooks
    // marked below. All evaluation, mutation, selection and pruning routines
    // are inherited. test_seeded checks the loop text against the frozen file.
    void evolve() {
        ++work[RESTARTS];
        cache.clear();pool.clear();
        vector<Result> population;
        bool strict=(island%4)==1;
        if(!strict)pool=initial;
        int a=int(initial.size());
        if(island%4==0) {
            for(int i=0;i<a;++i)for(int j=0;j<a;++j)if(!(j%3))
                for(int op=ADD;op<=HI;++op)if(op==SUB || j<=i)
                    inspect(two(op,initial[i].tree,initial[j].tree),MERGED);
        }
        mark(pool,EXISTING); // injection hook
        for(int i=0;i<3000;++i) {
            if(i<int(seeds.size())){inject(i);continue;} // injection hook
            if(i%2)inspect(prior(),RANDOM);
            else {
                auto left=initial[rng(a)].tree;
                auto right=initial[rng(a)].tree;
                Tree r=two(ADD+rng(4),left,right);
                inspect(complete(r),MERGED);
            }
        }
        prune(population);
        mark(population,SELECTED); // injection hook
        for(int g=0;g<24;++g) {
            ++work[ROUNDS];
            pool=population;
            int num=int(population.size());
            auto parent=[&](){return population[min(rng(num),rng(num))].tree;};
            for(int i=0;i<1100;++i) {
                Tree s=parent();
                int method=MUTATED;
                if(rng(4)==0) {
                    auto v=parent();
                    int k=rng(v.n),p=rng(s.n);
                    s=s.with(p,v.piece(k,v.end(k)));
                    method=CROSSED;
                } else {
                    s=mutate(s);
                    if(s.n<=MAX && rng(4)==0)s=mutate(s);
                }
                if(strict || (rng(6)==0 && g<20))s=complete(s);
                inspect(s,method);
            }
            if(!(g%2))neighborhood(population[0].tree);
            if(g%4==1)regraft(population[0].tree);
            if((g%3)==0) {
                for(int j=0;j<2;++j) {
                    auto t=population[j? rng(num):0].tree;
                    int choose[MAX],m=0;
                    for(int i=1;i<t.n;++i) {
                        int l=Shape(t.piece(i,t.end(i))).leaves;
                        if(l==2 || l==3)choose[m++]=i;
                    }
                    if(m)replace_site(t,choose[rng(m)],strict);
                }
            }
            prune(population);
            if(work[PERFECT] && g>=8)break;
        }
        mark(population,LAST); // injection hook
    }


    vector<Result> search() {
        build();
        // Do not expand a fitted raw channel except on short ambiguous transcripts.
        bool channel=any_of(archive.begin(),archive.end(),[](const Result& a){
            return a.tree.n==1 && a.error==0;});
        if(!channel || n<=32) {
            for(island=0;island<4*scale;++island) {
                evolve();
                if(work[PERFECT] && island>=1)break;
            }
        }
        archive.insert(archive.end(),alternate.begin(),alternate.end());
        mark(archive,ARCHIVED); // injection hook
        stable_sort(archive.begin(),archive.end(),best);
        vector<Result> diverse;
        Draw probes{0x3923bf79d8e595efULL};
        Values extra[V];
        for(auto& col:extra)for(int i=0;i<128;++i)col.x[i]=probes(7)-3;
        vector<array<int16_t,128>> seen;
        for(auto& r:archive) {
            const auto &a=frame.run(r.tree,extra,128);
            ++work[PROFILES];work[PROBENODES]+=r.tree.n;
            array<int16_t,128> p;
            for(int i=0;i<128;++i)p[i]=r.sign*a.x[i];
            if(find(seen.begin(),seen.end(),p)!=seen.end())continue;
            seen.push_back(p);diverse.push_back(r);
            if(diverse.size()==OUTPUT)break;
        }
        return diverse;
    }
};
}

extern "C" int rollup_seeded(int n,const int *x,const int *y,int scale,int *trees,
                             int64_t *usage,int m,const int *seeds,int64_t *trace) {
    if(n<1 || n>32 || scale<1 || scale>10 || m<0 || m>1024)return -1;
    Seeded s(n,x,y,scale);
    if(!s.load(m,seeds,trace))return -2;
    vector<Result> keep=s.search();
    for(auto& q:keep) {
        *trees++=q.error;*trees++=q.sign;*trees++=q.tree.n;
        for(int i=0;i<MAX;++i)*trees++=int(q.tree.a[i]);
    }
    copy(s.work.begin(),s.work.end(),usage);
    return int(keep.size());
}
