// Accelerator for local ballot edits and common projected risk. No host.
#include "rival.cpp"
extern "C" int council_edit(int* orders, const int* weights, int* log){
    // Thirteen slots, first one transitive. Others use three ballots.
    for(int k=0;k<13;k++){
        int num=k==0?1:3;
        int* order=orders+k*3*25;
        int rank[3][25]{};
        int* bill=log+k*4;
        for(int v=0;v<num;v++){
            for(int j=1;j<=24;j++){
                int a=order[v*25+j];
                if(a<1||a>24||rank[v][a])return -1;
                rank[v][a]=j;
            }
        }
        for(int pass=0;pass<4;pass++){
            bool edit=false;
            bill[0]++;
            for(int v=0;v<num;v++){
                int* row=order+v*25;
                for(int a=1;a<=24;a++){
                    int pos=rank[v][a],choice=pos,best=0;
                    for(int step:{1,-1}){
                        int gain=0;
                        for(int p=pos+step;p>=1&&p<=24;p+=step){
                            int b=row[p];bill[1]++;
                            if(num==3){
                                int l=(v+1)%3,r=(v+2)%3;
                                if((rank[l][a]>rank[l][b])==(rank[r][a]>rank[r][b]))continue;
                            }
                            bill[2]++;
                            gain+=step*weights[25*a+b];
                            if(gain>best){best=gain;choice=p;}
                        }
                    }
                    if(pos==choice)continue;
                    edit=true;bill[3]++;
                    int step=choice>pos?1:-1;
                    for(int p=pos;p!=choice;p+=step){
                        row[p]=row[p+step];rank[v][row[p]]=p;
                    }
                    row[choice]=a;rank[v][a]=choice;
                }
            }
            if(!edit)break;
        }
    }
    return 0;
}

extern "C" int council_score(int n,const int* x,const int* y,int count,
                               const int* payload,double* values,unsigned long long* bill){
    if(n<2||n>32||count<1||count>1024)return -1;
    for(int i=0;i<9*n;i++)if(x[i]<0||x[i]>24)return -1;
    for(int i=0;i<8*n;i++)if(y[i]<0||y[i]>1)return -1;
    try{
        Data data(n,x,y);
        Stream r(928031ULL+101*n);
        Posterior p(data,r,false);
        Projection proxy(data,p);
        for(int i=0;i<count;i++){
            const int* row=payload+i*76;
            if(row[0]<1||row[0]>3)return -2;
            Design g(row[0]);
            for(int v=0;v<g.size();v++){
                unsigned used=0;
                for(int j=0;j<=24;j++){
                    int t=row[1+25*v+j];
                    if(t<0||t>24||(j==0)!=(t==0)||(used&(1u<<t)))return -3;
                    used|=1u<<t;
                    g.o[v][j]=t;
                }
            }
            values[2*i]=proxy.loss(g,Projection::fine);
            values[2*i+1]=data.assess(g).ll;
        }
        auto& w=data.w;
        bill[0]=w.trajectories;bill[1]=w.goal_frames;bill[2]=w.cells;
        for(int k=0;k<4;k++){
            bill[3+k]=w.scores[k];bill[7+k]=w.proposals[k];
            bill[11+k]=w.accepted[k];bill[15+k]=w.local[k];
        }
        return 0;
    }catch(...){return -4;}
}
