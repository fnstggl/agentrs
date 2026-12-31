// Saturated template competitor for the two-eligible-bench rule.
#include "rival.cpp"
namespace {
int bits(Bits x){return __builtin_popcountll(x);}
unsigned pairmask(int e){return (1u<<geo.a[e])|(1u<<geo.b[e]);}
constexpr Bits allSlots=(1ULL<<45)-1;
struct Bound{
    unsigned fixed,earlier;
    int job,added,size;
};
struct Block{
    int role,start,width;
};
struct Atlas{
    Solver& a;
    const Input& source;
    vector<Bound> constraints;
    vector<Block> blocks;
    array<Bits,N> choices;
    Row hits{},contacts{};
    int step=0,width=0,domain_queries=0,tail=0,nodes=0,leaves=0,checks=0,prunes=0;
    bool found=false,cap=false,complete=false,limited=false;
    int maxnodes,quota;
    enum Phase{EXPAND,TEST,DIVIDE};
    Atlas(Solver& fit,bool buyer):a(fit),source(a.d),maxnodes(buyer?65000:360000),quota(buyer?64:176){
        choices.fill(allSlots);
    }
    void template_at(Order& word,int off){
        for(auto b:blocks)fill_n(word.begin()+off+b.start,b.width,b.role);
    }
    static int count(unsigned reply,int start,int len){
        return __builtin_popcount((reply>>start)&((1u<<len)-1));
    }
    void restrict_to(int label,unsigned feature,int count){
        Bits out=0;
        for(Bits z=choices[label];z;z&=z-1){
            int e=__builtin_ctzll(z);
            if(bits(feature&pairmask(e))==count)out|=1ULL<<e;
        }
        if(!out)throw runtime_error("impossible block");
        choices[label]=out;
    }
    Bits forced()const{
        Bits m=0;
        for(auto b:choices)if(bits(b)==1)m|=b;
        return m;
    }
    void reduce(){
        Bits before=0,mask=forced();
        while(mask!=before){
            for(auto& c:choices)if(bits(c)>1){
                c&=~mask;
                if(!c)throw runtime_error("edge uniqueness");
            }
            before=mask;mask=forced();
        }
    }
    bool expand_word(Order& next){
        if(width>=9||step>=6)return false;
        unsigned covered=(1u<<width)-1;
        vector<pair<double,int>> order;
        for(int j=0;j<N;j++){
            int one=0,two=0;
            for(Bits z=choices[j];z;z&=z-1){
                int e=__builtin_ctzll(z);
                int delta=bits(pairmask(e)&~covered);
                one+=delta==1;two+=delta==2;
            }
            if(!one&&!two)continue;
            double weight=(one+.06*two)/bits(choices[j])-.04*hits[j];
            order.emplace_back(-weight,j);
        }
        if(order.empty())return false;
        sort(order.begin(),order.end());
        template_at(next,0);
        int at=width;
        for(auto [unused,q]:order)if(at+1<W){
            next[at++]=q;next[at++]=q;
        }
        return true;
    }
    void learn_strip(const Word& log){
        int off=width;
        unsigned initial=(1u<<width)-1;
        unsigned previous=0;
        int total=width;
        bool extend=true;
        for(int j=off;j+1<W&&log.x[j]>=0;j+=2){
            int q=log.x[j],gain=count(log.y,j,2);
            total+=gain;
            if(total>10)throw runtime_error("inconsistent observations");
            hits[q]++;
            if(extend){
                // Existing part has exactly the first width vertices.
                restrict_to(q,(1u<<width)-1,2-gain);
                if(gain==2&&width>0&&step<4)extend=false;
                if(extend&&gain>0){
                    if(gain==2)choices[q]=1ULL<<geo.label[width][width+1];
                    else if(width==2)choices[q]=1ULL<<geo.label[0][width];
                    else restrict_to(q,1u<<width,1);
                    blocks.push_back({q,width,gain});
                    width+=gain;
                }
            }
            if(!extend){
                constraints.push_back({initial,previous,q,gain,total});
                contacts[q]++;
                for(unsigned z=previous;z;z&=z-1)contacts[__builtin_ctz(z)]++;
            }
            previous|=1u<<q;
        }
        step++;
        reduce();
    }
    int test_subject(){
        int top=-1;
        double best=0;
        array<int,10> id{};
        for(int j=0;j<width;j++)id[j]=j;
        for(auto b:blocks)if(b.width==2)id[b.start+1]=b.start;
        for(int j=width;j<10;j++)id[j]=width;
        for(int j=0;j<N;j++)if(bits(choices[j])>1){
            int freq[100]{};
            int classes=0;
            for(Bits z=choices[j];z;z&=z-1){
                int e=__builtin_ctzll(z);
                int code=id[geo.a[e]]*10+id[geo.b[e]];
                classes+=freq[code]++==0;
            }
            if(classes<2)continue;
            double info=.003*contacts[j];
            for(int f:freq)if(f){
                double p=double(f)/bits(choices[j]);
                info-=p*log(p);
            }
            if(info>best)best=info,top=j;
        }
        return top;
    }
    Phase next(Order& word){
        word.fill(-1);
        if(expand_word(word))return EXPAND;
        int q=test_subject();
        if(q<0)return DIVIDE;
        word[0]=word[1]=q;
        template_at(word,2);
        return TEST;
    }
    void learn_subject(const Word& log){
        int q=log.x[0];
        for(auto b:blocks){
            int lost=b.width-count(log.y,2+b.start,b.width);
            unsigned mask=((1u<<b.width)-1)<<b.start;
            restrict_to(q,mask,lost);
        }
        reduce();
        domain_queries++;
    }
    bool decode(){
        if(source.n==2||!(source.logs[2].y&2))return false;
        for(int i=2;i<source.n;i++){
            Order schedule;
            auto stage=next(schedule);
            if(stage==DIVIDE||source.logs[i].x!=schedule){
                tail=source.n-i;break;
            }
            if(stage==EXPAND)learn_strip(source.logs[i]);
            else learn_subject(source.logs[i]);
        }
        return found=step>0;
    }
    bool consistent(const Row& v,unsigned active){
        for(auto& c:constraints){
            unsigned cover=c.fixed;
            for(unsigned z=c.earlier&~active;z;z&=z-1)cover|=pairmask(v[__builtin_ctz(z)]);
            int missing=bits(c.earlier&active);
            if(bits(cover)>c.size-c.added||bits(cover)+2*missing<c.size-c.added)return false;
            if(!(active>>c.job&1)){
                int upper=bits(pairmask(v[c.job])&~cover);
                if(upper<c.added||(!missing&&upper!=c.added))return false;
            }
        }
        return true;
    }
    bool enumerate(Row& v,unsigned active,Bits occupied,bool sample){
        if(nodes>=maxnodes){cap=true;return true;}
        nodes++;
        if(!active){
            leaves++;
            for(auto t=source.logs.rbegin();t!=source.logs.rend();t++){
                checks++;
                if(output<2>(v,t->x.data(),W)!=t->y)return false;
            }
            a.pool.add(v,Fill,0);
            if(int(a.pool.saved.size())>=quota){limited=true;return true;}
            return sample;
        }
        int score=-1000000,q=-1;
        Bits slots=0;
        for(unsigned z=active;z;z&=z-1){
            int j=__builtin_ctz(z);
            Bits options=choices[j]&~occupied;
            if(!options)return false;
            int value=(contacts[j]>0?16000:0)+90*contacts[j]-190*bits(options)+a.rng.ix(64);
            if(value>score){q=j;score=value;slots=options;}
        }
        active^=1u<<q;
        array<int,D> order;int n=0;
        for(Bits z=slots;z;z&=z-1)order[n++]=__builtin_ctzll(z);
        a.rng.permute(order,n);
        for(int j=0;j<n;j++){
            int e=v[q]=order[j];
            if(!consistent(v,active)){prunes++;continue;}
            if(enumerate(v,active,occupied|(1ULL<<e),sample))return true;
        }
        return false;
    }
    void build(){
        Row v{};
        unsigned unresolved=0;
        Bits taken=0;
        double volume=1;
        for(int j=0;j<N;j++){
            int n=bits(choices[j]);
            volume*=n;
            if(n==1)v[j]=__builtin_ctzll(choices[j]),taken|=choices[j];
            else unresolved|=1u<<j;
        }
        bool sample=volume>12000&&tail==0;
        int trials=sample?3*quota:1;
        while(trials-->0&&!cap&&!limited){
            if(!enumerate(v,unresolved,taken,sample)){complete=true;break;}
        }
        a.pool.trim(quota);
    }
    string bill()const{
        ostringstream os;
        os<<"\"recognized\":"<<int(found)<<",\"width\":"<<width<<",\"discovery\":"<<step
          <<",\"domains\":[";
        for(int i=0;i<N;i++){if(i)os<<',';os<<bits(choices[i]);}
        os<<"],\"tests\":"<<domain_queries<<",\"adaptive\":"<<tail
          <<",\"strips\":"<<constraints.size()<<",\"nodes\":"<<nodes<<",\"node_cap\":"<<maxnodes
          <<",\"stopped\":"<<int(cap)<<",\"pool_limit\":"<<quota<<",\"limited\":"<<int(limited)
          <<",\"enumerated\":"<<int(complete)<<",\"assignments\":"<<leaves
          <<",\"direct_frames\":"<<checks*W<<",\"pruned\":"<<prunes;
        return os.str();
    }
};
void print_offer(ostream& out,Campaign& c,const Order& x){
    // Atlas pads short offers with idle (-1 internally), which have no
    // exposure slot. Only forecast the committed fixed word here.
    double p[W]{};
    for(size_t i=0;i<c.weights.size();i++){
        unsigned z=emitted(c.a.pool.saved[i],x.data(),W);
        for(int j=0;j<W;j++)if(z>>j&1)p[j]+=c.weights[i];
    }
    c.a.meter.menu_words++;
    c.a.meter.menu_frames+=c.weights.size()*W;
    for(double& u:p)u=clamp(c.a.d.flip?1-u:u,0.,1.);
    out<<"\"word\":[";
    for(int i=0;i<W;i++){if(i)out<<',';out<<x[i]+1;}
    out<<"],\"p\":[";
    for(int i=0;i<W;i++){if(i)out<<',';out<<p[i];}
    out<<"],\"offers\":1";
}
string atlas_call(int n,const int* x,const int* y,bool buyer,Config config){
    Solver r(n,x,y,buyer,config);
    Atlas special(r,buyer);
    bool recognized=special.decode();
    if(!recognized&&n>2)return call(n,x,y,buyer,config);
    if(recognized)special.build();
    int fallback=r.pool.saved.empty();
    if(fallback)r.build();
    ostringstream out;out<<setprecision(17)<<'{';
    if(buyer){
        Order next;
        auto policy=special.next(next);
        Campaign c(r);
        if(policy==Atlas::DIVIDE)c.propose(out);
        else print_offer(out,c,next);
        out<<",\"phase\":"<<int(policy);
    }else{
        int pick=r.representative();
        out<<"\"chosen\":";serialize(out,r.pool.saved[pick]);
        out<<",\"choice_index\":"<<pick<<",\"paid_errors\":"<<r.pool.saved[pick].violations;
    }
    out<<",\"first\":";serialize(out,r.pool.saved[0]);
    out<<",\"atlas\":{"<<special.bill()<<"},\"search\":{"<<r.meter.report()
       <<"},\"invert\":"<<r.d.flip<<",\"prefix\":"<<n<<",\"modulo\":"<<int(r.modulo)
       <<",\"best\":"<<r.pool.best<<",\"fits\":"<<r.pool.seen.size()
       <<",\"retained\":"<<r.pool.saved.size()<<",\"exact\":"
       <<count_if(r.pool.saved.begin(),r.pool.saved.end(),[](auto& p){return p.energy==0;})
       <<",\"fallback\":"<<int(r.fallback)<<",\"used_rank\":"<<fallback
       <<",\"paths_limit\":"<<config.paths<<",\"passes_limit\":"<<config.passes<<'}';
    return out.str();
}
}
extern "C" int atlas(int n,const int* x,const int* y,int buyer,int paths,int passes,int flips,
                     char* text,int length){
    try{
        if(n<2||n>32||paths<1||passes<1||flips<0)return 1;
        for(int j=0;j<n*W;j++)if(x[j]<0||x[j]>24||y[j]<0||y[j]>1)return 2;
        auto s=atlas_call(n,x,y,buyer,{paths,passes,flips});
        if(int(s.size())>=length)return 3;
        copy(s.begin(),s.end(),text);text[s.size()]=0;return 0;
    }catch(const exception& e){snprintf(text,length,"%s",e.what());return 4;}
}
