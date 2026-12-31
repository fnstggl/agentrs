// Transcript-compatible one-backup alternatives. Raw integer column maps only.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
using U=uint8_t;
inline int follow(const U *p,const U *actions,bool ret,int start,int n,int site,int alt) {
    int cur=start;
    for(int page=0;page<n;page++,p+=24) {
        int prev=cur;
        for (int j=0;j<9;j++){
            int next=p[4*actions[2*j]+cur];
            if(next==(ret?prev:cur))
                next=p[4*(j==site?alt:actions[2*j+1])+cur];
            prev=cur; cur=next;
        }
    }
    return cur;
}
inline int seen(const U* p,const U* a,bool ret,int root,int j,int b) {
    return 4*follow(p,a,ret,root,2,j,b)+follow(p,a,ret,(root+1)%4,2,j,b);
}
extern "C" int route(const U *p,const U *a,bool ret,int start,int n) {
    return follow(p,a,ret,start,n,-1,0);
}
// For each cap and site, store count matching and the fresh class votes.
extern "C" void fibers(int m,const U* orders,const U* roots,const U* letters,
    const U* fresh,const U* goals,U* out) {
    const int caps[4]={12,14,28,30};
    for (int row=0;row<m;row++) {
        const U* paid=orders+30*48*row;
        const U* a=letters+18*row;
        const U* starts=roots+30*row;
        for(int law=0;law<2;law++) {
            int answer[30];
            for (int t=0;t<30;t++) answer[t]=seen(paid+48*t,a,law,starts[t],-1,0);
            for(int j=0;j<9;j++) {
                int n[4]={}, vote[4][2][4]={};
                for(int b=0;b<6;b++) {
                    if(b==a[2*j]) continue;
                    int t=30;
                    if (b!=a[2*j+1]) {
                        for(int u=0;u<30;u++) if(seen(paid+48*u,a,law,starts[u],j,b)!=answer[u]) {
                            t=u;break;
                        }
                    }
                    if(t<caps[0]) continue;
                    for(int k=0;k<2;k++) {
                        int end=follow(fresh+96*(2*row+k),a,law,goals[2*row+k],4,j,b);
                        for(int z=0;z<4 && caps[z]<=t;z++){
                            vote[z][k][end]++;
                            if(!k) n[z]++;
                        }
                    }
                }
                for(int z=0;z<4;z++){
                    *out++=n[z];
                    for(int k=0;k<2;k++)
                       *out++=*std::max_element(vote[z][k],vote[z][k]+4);
                }
            }
        }
    }
}
