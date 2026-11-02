#include <vector>
#include <algorithm>
static void advance_impl(int N,int G,int T,const double*p,const double*ie,const double*d,const int*ptr,const int*col,const int*grp,const double*cnt,double*v,double*vm,double*s,double*I,double*Im,double*a,double*rho,float*r,int*ref,double*trace,double*elig,const long long*pre,const long long*post,int E,const int*observed,int M,double*recorded){
 std::vector<double> rec(N),mean(G);
 for(int t=0;t<T;t++){
  std::fill(mean.begin(),mean.end(),0.);
  for(int i=0;i<N;i++)mean[grp[i]]+=rho[i];
  for(int g=0;g<G;g++)mean[g]/=cnt[g];
  std::fill(rec.begin(),rec.end(),0.);
  // Source columns in ascending source order preserve each target sum order.
  for(int j=0;j<N;j++)if(s[j]!=0.)for(int k=ptr[j];k<ptr[j+1];k++)rec[col[k]]+=d[k]*s[j];
  for(int i=0;i<N;i++)rec[i]/=(1.+p[8]*(mean[grp[i]]/p[9]));
  for(int i=0;i<N;i++){
   I[i]=p[1]*I[i]+(1.-p[1])*rec[i];Im[i]+=p[10]*(I[i]-Im[i]);
   double drive=I[i]+(ie?ie[i]:0.);
   double vv=p[3]+p[0]*(v[i]-p[3])+drive-a[i];
   v[i]=ref[i]<=0?vv:p[3];s[i]=v[i]>p[4]?1.:0.;if(s[i]>0.)v[i]=p[3];
   vm[i]+=p[11]*(v[i]-vm[i]);ref[i]=s[i]>0.?int(p[5]):ref[i]-1;
   a[i]=p[2]*a[i]+p[6]*s[i];rho[i]+=p[10]*(s[i]/p[12]-rho[i]);r[i]=float(rho[i]*p[7]);
  }
  if(trace){
   for(int i=0;i<N;i++)trace[i]*=p[13];
   for(int k=0;k<E;k++){elig[k]*=p[14];elig[k]+=(trace[pre[k]]*s[post[k]]-1.05*s[pre[k]]*trace[post[k]]);elig[k]=std::max(-5.,std::min(5.,elig[k]));}
   for(int i=0;i<N;i++)trace[i]+=s[i];
  }
  if(recorded)for(int k=0;k<M;k++){
   int i=observed[k];double*row=recorded+(t*M+k)*5;
   row[0]=v[i];row[1]=I[i];row[2]=a[i];row[3]=s[i];row[4]=rho[i];
  }
 }
}

// Preserve the existing ABI; recording never feeds the state update.
extern "C" void advance(int N,int G,int T,const double*p,const double*ie,const double*d,const int*ptr,const int*col,const int*grp,const double*cnt,double*v,double*vm,double*s,double*I,double*Im,double*a,double*rho,float*r,int*ref,double*trace,double*elig,const long long*pre,const long long*post,int E){
 advance_impl(N,G,T,p,ie,d,ptr,col,grp,cnt,v,vm,s,I,Im,a,rho,r,ref,trace,elig,pre,post,E,nullptr,0,nullptr);
}

extern "C" void advance_recorded(int N,int G,int T,const double*p,const double*ie,const double*d,const int*ptr,const int*col,const int*grp,const double*cnt,double*v,double*vm,double*s,double*I,double*Im,double*a,double*rho,float*r,int*ref,double*trace,double*elig,const long long*pre,const long long*post,int E,const int*observed,int M,double*recorded){
 advance_impl(N,G,T,p,ie,d,ptr,col,grp,cnt,v,vm,s,I,Im,a,rho,r,ref,trace,elig,pre,post,E,observed,M,recorded);
}
