// Reduced ordered multivalued decision diagrams on the terminal frame.
#include <array>
#include <unordered_map>
#include <vector>
#include <stdexcept>
namespace terminal {
using Count = unsigned __int128;
using Key = uint64_t;
constexpr int B = 125;
constexpr int MAX_NODES = 60000;
constexpr int MAX_WORK = 25000000;
struct Stop {};
struct Node {
    int level;
    std::array<int,B> branch;
};
struct Diagram {
    const int8_t *side;
    const int32_t *mass;
    int64_t *work;
    std::vector<Node> nodes;
    std::unordered_multimap<Key,int> index;
    std::unordered_map<Key,int> applied;
    std::unordered_map<Key,Count> differences;
    int variable[5],rank[5];
    Count scale[6][6];
    int width(int i) const { return i==0?5:B; }
    explicit Diagram(const int8_t *f,const int32_t *weights,int64_t *stats):
        side(f),mass(weights),work(stats) {
        nodes.reserve(MAX_NODES);
        for(int i=0;i<25;++i) nodes.push_back(Node{5,{}});
        for(int i=0;i<=5;++i) {
            scale[i][i]=1;
            for(int j=i;j<5;++j) scale[i][j+1]=scale[i][j]*(j?244140625:5);
        }
    }
    void budget(int n) {
        work[0]+=n;
        if (work[0]>MAX_WORK) throw Stop();
    }
    int intern(const Node &node) {
        const int n=width(node.level);
        bool same=true;
        Key key=node.level+97;
        for(int i=0;i<n;++i) {
            key=key*1000003+node.branch[i];
            same&=node.branch[i]==node.branch[0];
        }
        if(same) return node.branch[0];
        auto pair=index.equal_range(key);
        for(auto it=pair.first;it!=pair.second;++it) {
            const Node &old=nodes[it->second];
            if(old.level==node.level && std::equal(node.branch.begin(),node.branch.begin()+n,
                                                   old.branch.begin())) return it->second;
        }
        if (nodes.size()>=MAX_NODES) throw Stop();
        int id=nodes.size();
        index.emplace(key,id);
        nodes.push_back(node);
        work[1]=nodes.size();
        return id;
    }
    int child(int root,int level,int j) const {
        return nodes[root].level==level?nodes[root].branch[j]:root;
    }
    // Token 0..63 is a side-dependent operation and 64..131 is resolved.
    int apply(int root,int token) {
        Key key=Key(root)*256+token;
        auto old=applied.find(key);
        if(old!=applied.end()) return old->second;
        int level=nodes[root].level;
        const int target=token<64?rank[1+token/16]:6;
        int result;
        if(level==5 && target==6) {
            result=12+Worker::update((token-64)/17,(token-64)%17-8,root-12);
        } else {
            level=std::min(level,target);
            Node row{level,{}};
            budget(width(level));
            for(int j=0;j<width(level);++j) {
                int op=token;
                if(level==target) {
                    const int u=side[4*j+(token/4)%4];
                    op=64+17*(token%4)+u+8;
                }
                row.branch[j]=apply(child(root,level,j),op);
            }
            result=intern(row);
        }
        applied.emplace(key,result);
        return result;
    }
    int depth(int a,int b) const { return std::min(nodes[a].level,nodes[b].level); }
    Count distance(int a,int b) {
        if(a==b) return 0;
        int l=depth(a,b);
        if(l==5) return 1;
        if(a>b) std::swap(a,b);
        Key k=Key(a)*MAX_NODES+b;
        auto found=differences.find(k);
        if(found!=differences.end()) return found->second;
        budget(width(l));
        Count total=0;
        for(int j=0;j<width(l);++j) {
            int s=child(a,l,j),t=child(b,l,j);
            if(s!=t) total+=distance(s,t)*scale[l+1][depth(s,t)]*(l?mass[j]:1);
        }
        differences.emplace(k,total);
        ++work[2];
        return total;
    }
    void witness(int a,int b,uint8_t *letter) const {
        letter[0]=2;
        for(int j=1;j<=4;++j) letter[j]=62;
        while(depth(a,b)<5) {
            int l=depth(a,b), j=0;
            while(j<width(l) && child(a,l,j)==child(b,l,j)) ++j;
            if(j==width(l)) throw std::logic_error("noncanonical diagram");
            letter[variable[l]]=j;
            a=child(a,l,j); b=child(b,l,j);
        }
    }
};
}

extern "C" int analyze(int n,const uint8_t *programs,const int8_t *side,const int32_t *mass,
                       const int32_t *order,int32_t *classes,uint64_t *out,uint8_t *proof,
                       int64_t *costs) {
    if(n<1 || n>512) return 2;
    try {
        terminal::Diagram d(side,mass,costs);
        for(int i=0;i<5;++i) {
            if(order[i]<0 || order[i]>4) return 2;
            d.variable[i]=order[i];
            d.rank[order[i]]=i;
        }
        terminal::Node start{0,{}};
        for(int i=0;i<5;++i) start.branch[i]=4+4*i;
        int y=d.intern(start);
        for(int i=0;i<n;++i) {
            int r=y;
            for(int k=0;k<8;++k) {
                int t=programs[i*8+k];
                if(t==255) continue;
                if(t>=64) return 2;
                r=d.apply(r,t);
            }
            classes[i]=r;
        }
        for(int i=0;i<n;++i) for(int j=0;j<i;++j) {
            int a=classes[i],b=classes[j];
            if(a==b) continue;
            auto delta=d.distance(a,b)*d.scale[0][d.depth(a,b)];
            out[2*(i*n+j)]=uint64_t(delta);
            out[2*(i*n+j)+1]=uint64_t(delta>>64);
            d.witness(a,b,proof+5*(i*n+j));
        }
        return 0;
    } catch(const terminal::Stop&) {
        return 1;
    } catch(...) {
        return 3;
    }
}
