#include <cmath>
#include <vector>
extern "C" void rate_step(int n,int groups,int steps,const int* ptr,const int* idx,const float* data,const int* group,const double* counts,float* r,const float* ext,double dt_tau,double norm,double max_rate){
 std::vector<float> rec(n);std::vector<double> sums(groups);
 for(int t=0;t<steps;++t){
  std::fill(sums.begin(),sums.end(),0.);
  for(int i=0;i<n;++i)sums[group[i]]+=double(r[i]);
  for(int i=0;i<n;++i){float acc=0.;for(int k=ptr[i];k<ptr[i+1];++k)acc+=data[k]*r[idx[k]];rec[i]=acc;}
  for(int i=0;i<n;++i){double drive=double(rec[i])/(1.+norm*sums[group[i]]/counts[group[i]])+(ext?double(ext[i]):0.);double target=max_rate*std::tanh(std::fmax(drive,0.)/max_rate);r[i]=float(double(r[i])+dt_tau*(target-double(r[i])));}
 }
}
