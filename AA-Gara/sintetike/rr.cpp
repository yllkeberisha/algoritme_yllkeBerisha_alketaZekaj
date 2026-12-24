// Deterministic ruin & recreate (C++ port of clipp/hybrid.py section 6).
// Deterministic: no random generator, no clock. Fixed irrational-step counters; "start" sets where they begin.
// usage: rr instance.txt out.seq iterations start [hot cold avgRemoved maxString] [warm.seq]
#include <bits/stdc++.h>
using namespace std; typedef unsigned long long u64;
static const int FAR=1<<28;
struct Sweep{ u64 step,state; Sweep(int prime,u64 start){ long double r=sqrtl((long double)prime); r-=floorl(r); step=(u64)(r*18446744073709551616.0L)|1; state=step*start; }
  double u(){ state+=step; return (state>>11)*(1.0/9007199254740992.0);} int pick(int c){ int x=(int)(u()*c); return x<c?x:c-1; } };
struct Route{ vector<int> t,o,E,S,L; int dur=0; };
int N,Mm,T,C,D; double al; vector<int> A,B,Dr,Ti,Le,Rq; vector<char> Ca; vector<int> cap;
int n; vector<int> st; vector<vector<int>> d; 
int main(int c,char**v){
  ifstream f(v[1]); f>>N>>Mm>>T>>C>>D>>al; A.resize(Mm);B=Dr=Ti=Le=Rq=A;Ca.resize(Mm);
  for(int j=0;j<Mm;j++)f>>A[j]>>B[j]>>Dr[j]>>Ti[j]>>Le[j]>>Ca[j]>>Rq[j];
  cap.resize(C); for(auto&q:cap){char x;f>>x;q=x=='S'?10:x=='M'?20:30;}
  long long iters=atoll(v[3]); u64 start=atoll(v[4]);
  double hot=c>5?atof(v[5]):3e-3,cold=c>6?atof(v[6]):3e-5,avg=c>7?atof(v[7]):10,maxs=c>8?atof(v[8]):10;
  d.assign(N,vector<int>(N,FAR)); for(int i=0;i<N;i++)d[i][i]=0;
  for(int j=0;j<Mm;j++){d[A[j]][B[j]]=min(d[A[j]][B[j]],Ti[j]); if(Dr[j]==2)d[B[j]][A[j]]=min(d[B[j]][A[j]],Ti[j]);}
  for(int k=0;k<N;k++)for(int i=0;i<N;i++)for(int j=0;j<N;j++)d[i][j]=min(d[i][j],d[i][k]+d[k][j]);
  vector<vector<int>> r=d; for(int i=0;i<N;i++)for(int j=0;j<N;j++)r[j][i]=d[i][j];
  double LM=0,WM=0; for(int j=0;j<Mm;j++)if(Ca[j]!='C'){LM+=Le[j];WM+=(30.-Rq[j])*Le[j];}
  auto delta=[&](int j,int q){ return al*Le[j]/LM-(1-al)*(q-Rq[j])*Le[j]/WM; };
  vector<vector<double>> val(C); vector<char> must; vector<int> tm; vector<double> bestv; set<int> caps(cap.begin(),cap.end());
  for(int j=0;j<Mm;j++){ if(Ca[j]=='C')continue; double b=-1e9; for(int q:caps)if(q>=Rq[j])b=max(b,delta(j,q));
    if(Ca[j]!='M'&&b<=1e-15)continue; st.push_back(j); must.push_back(Ca[j]=='M'); tm.push_back(Ti[j]); bestv.push_back(b);
    for(int k=0;k<C;k++){ double x=cap[k]>=Rq[j]?delta(j,cap[k]):-1e9; if(Ca[j]!='M'&&x<=1e-15)x=-1e9; val[k].push_back(x);} }
  n=st.size();
  vector<vector<int>> near(n); for(int i=0;i<n;i++){ vector<pair<int,int>> z; for(int k=0;k<n;k++){ int a=A[st[i]],b=B[st[i]],x=A[st[k]],y=B[st[k]];
      int q=min({d[a][x],d[a][y],d[b][x],d[b][y]})+min({d[x][a],d[y][a],d[x][b],d[y][b]}); z.push_back({k==i?-1:q,k}); } sort(z.begin(),z.end()); for(auto&p:z)near[i].push_back(p.second);}
  vector<Route> R(C); for(auto&x:R){x.E={D};x.S={D};x.L={0};} vector<int> wh(n,-1); vector<double> pen(n);
  double base=0.02; double mt=0;int mc=0; for(int i=0;i<n;i++)if(must[i]){mt+=tm[i];mc++;} mt/=max(1,mc);
  for(int i=0;i<n;i++)pen[i]=must[i]?base*(0.5+0.5*tm[i]/mt):0;
  Sweep area(2,start),lost(3,start),amount(5,start),len(7,start),off(11,start),skip(13,start),acc(17,start),rule(19,start),pr(23,start),coin(29,start),mix(31,start);
  double sumO=0; for(int i=0;i<n;i++)sumO+=fabs(bestv[i]); double P0=max(sumO,0.3)/((double)C*T);
  auto place=[&](int k,int h,int i,int o){ Route&x=R[k]; int s=o?B[st[i]]:A[st[i]],e=o?A[st[i]]:B[st[i]]; int a=d[x.E[h]][s],b=d[e][x.S[h]];
    x.dur+=a+b-x.L[h]+tm[i]; x.L[h]=b; x.L.insert(x.L.begin()+h,a); x.E.insert(x.E.begin()+h+1,e); x.S.insert(x.S.begin()+h,s); x.t.insert(x.t.begin()+h,i); x.o.insert(x.o.begin()+h,o); wh[i]=k; };
  auto cut=[&](int k,int lo,int hi,vector<int>&g){ Route&x=R[k]; int j=d[x.E[lo]][x.S[hi]]; for(int h=lo;h<=hi;h++)x.dur-=x.L[h]; for(int h=lo;h<hi;h++){x.dur-=tm[x.t[h]];wh[x.t[h]]=-1;g.push_back(x.t[h]);}
    x.dur+=j; x.L[lo]=j; x.L.erase(x.L.begin()+lo+1,x.L.begin()+hi+1); x.E.erase(x.E.begin()+lo+1,x.E.begin()+hi+1); x.S.erase(x.S.begin()+lo,x.S.begin()+hi); x.t.erase(x.t.begin()+lo,x.t.begin()+hi); x.o.erase(x.o.begin()+lo,x.o.begin()+hi);};
  vector<Route> sv(C); vector<char> sd(C,0); vector<int> sl; auto save=[&](int k){ if(!sd[k]){sd[k]=1;sl.push_back(k);sv[k]=R[k];} };
  int cb[4096];
  auto ins=[&](int i,double price,double blink)->bool{ double top=-1e300;int bk=-1,bh=0,bo=0; int j=st[i];
    for(int k=0;k<C;k++){ double vv=val[k][i]; if(vv<-1e8)continue; Route&x=R[k]; int room=T-x.dur-tm[i]; int m=x.E.size();
      if(blink>0&&skip.u()<blink)continue;
      for(int o=0;o<Dr[j];o++){ int s=o?B[j]:A[j],e=o?A[j]:B[j]; const int*in=r[s].data(),*ou=d[e].data(),*E=x.E.data(),*S=x.S.data(),*L=x.L.data(); int mn=INT_MAX;
        for(int h=0;h<m;h++){cb[h]=in[E[h]]+ou[S[h]]-L[h];} for(int h=0;h<m;h++)mn=min(mn,cb[h]);
        if(mn<=room){ double q=vv-price*(mn+tm[i]); if(q>top){top=q;bk=k;bo=o;bh=0;while(cb[bh]!=mn)bh++;} } } }
    if(bk<0)return false; save(bk); place(bk,bh,i,bo); return true; };
  if(c>9){ ifstream w(v[9]); string line; int k=0; while(k<C&&getline(w,line)){ stringstream ss(line); int o; while(ss>>o){ int j=o>>1; int i=lower_bound(st.begin(),st.end(),j)-st.begin(); if(i<n&&st[i]==j&&wh[i]<0)place(k,R[k].t.size(),i,o&1);} k++; } }
  { vector<int> o(n); iota(o.begin(),o.end(),0); stable_sort(o.begin(),o.end(),[&](int a,int b){return must[a]!=must[b]?must[a]>must[b]:tm[a]>tm[b];}); for(int i:o)if(wh[i]<0)ins(i,P0,0); }
  for(int k:sl)sd[k]=0; sl.clear();
  auto obj=[&](double&g,int&ms){ double z=0;g=0;ms=0; for(int i=0;i<n;i++){ if(wh[i]>=0){g+=val[wh[i]][i];} else if(must[i]){ms++;z-=pen[i];} } long long tot=0; for(auto&x:R)tot+=x.dur; return g+z-0.02*P0*tot; };
  double g;int ms; double cur=obj(g,ms); double bg=-1e9;int bm=1e9; vector<Route> best=R; bm=ms;bg=g; vector<int> ow(n),mark(n,0),todo,open; int stamp=0;
  double cl=log(cold/hot),heat=hot; 
  for(long long it=0;it<iters;it++){ if((it&255)==0)heat=hot*exp(cl*it/iters);
    int seed; open.clear(); bool lo=it&1; if(lo){ bool onlyM=ms>0&&(it&2); for(int i=0;i<n;i++)if(wh[i]<0&&(!onlyM||must[i]))open.push_back(i);} 
    if(lo&&!open.empty())seed=open[lost.pick(open.size())]; else seed=area.pick(n);
    int served=0; for(auto&x:R)served+=x.t.size(); double ls=min(maxs,max(1.,(double)served/C)); double kk=4*avg/(1+ls)-1; int cnt=1+(int)(amount.u()*kk);
    todo.clear(); stamp++; 
    for(int i:near[seed]){ if((int)sl.size()>=cnt)break; int k=wh[i]; if(k<0||sd[k])continue; Route&x=R[k]; int sz=x.t.size(); int l=1+len.pick(max(1,(int)min(ls,(double)sz))); l=min(l,sz);
      save(k); int h=find(x.t.begin(),x.t.end(),i)-x.t.begin(); int lw=max(0,h-l+1),hi=min(h,sz-l); int a=lw+off.pick(hi-lw+1); size_t b=todo.size();
      // split string: keep a middle part now and then
      if(l>2&&coin.u()<0.3){ int keep=1+len.pick(max(1,l/2)); int p=a+off.pick(l-keep+1); int e=a+l; if(p+keep<e)cut(k,p+keep,e,todo); if(p>a)cut(k,a,p,todo);} else cut(k,a,a+l,todo);
      for(size_t z=b;z<todo.size();z++){ow[todo[z]]=k;mark[todo[z]]=stamp;} }
    int extra=0,mx=(coin.u()<0.5)?6:25; for(int i:near[seed]){ if(extra>=mx)break; if(wh[i]<0&&mark[i]!=stamp){ow[i]=-1;mark[i]=stamp;todo.push_back(i);extra++;} }
    if(ms>0)for(int i=0;i<n;i++)if(must[i]&&wh[i]<0&&mark[i]!=stamp){ow[i]=-1;mark[i]=stamp;todo.push_back(i);}
    int ru=rule.pick(6); vector<pair<double,int>> od; od.reserve(todo.size()); for(size_t z=0;z<todo.size();z++){int i=todo[z]; double key; switch(ru){case 0:key=-tm[i];break;case 1:key=-bestv[i]/max(1,tm[i]);break;case 2:key=d[D][A[st[i]]];break;case 3:key=-d[D][A[st[i]]];break;case 4:key=-Rq[st[i]]*1e6-tm[i];break;default:key=mix.u();} od.push_back({key+(must[i]?-1e12:0),i});}
    sort(od.begin(),od.end()); static const double pf[5]={0.03,0.2,0.6,1.5,4}; double price=P0*pf[pr.pick(5)];
    for(auto&p:od){ if(!must[p.second]&&coin.u()<0.05)continue; ins(p.second,price,0.03);} 
    double ng;int nm; double nw=obj(ng,nm); double u=acc.u(); if(u<1e-12)u=1e-12;
    if(nw>cur+heat*log(u)){ cur=nw;g=ng;ms=nm; if(nm<bm||(nm==bm&&ng>bg+1e-13)){bm=nm;bg=ng;best=R;} }
    else { for(int k:sl)R[k]=sv[k]; for(int i:todo)wh[i]=ow[i]; }
    for(int k:sl)sd[k]=0; sl.clear();
  }
  ofstream w(v[2]); for(auto&x:best){ for(size_t h=0;h<x.t.size();h++)w<<(h?" ":"")<<2*st[x.t[h]]+x.o[h]; w<<"\n"; }
  printf("%s start %llu missing %d score %.9f\n",v[1],start,bm,1-al+bg);
}
