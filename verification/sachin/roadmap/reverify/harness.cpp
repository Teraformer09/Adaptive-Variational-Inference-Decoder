// Mode V: "V t0..t20" -> "V llr9 | proj9" (prior = baseline init).
// Mode H: "H h0..h15" -> for iters 20,22,300: "| theta21 proj9"
#define private public
#include "inference/noise_model.h"
#include "estimator/lbfgs_solver.h"
#include <iostream>
#include <sstream>
#include <string>
int main(){ std::string line;
 while(std::getline(std::cin,line)){ std::istringstream in(line); std::string m; in>>m;
  if(m=="V"){ NoiseModel nm; nm.init(); for(int k=0;k<NM_N_PARAMS;k++) in>>nm.theta_(k); nm.compute_joint_distribution(); nm.compute_p_eff();
   int16_t a[NM_N_QUBIT],b[NM_N_QUBIT]; nm.to_q7_8_llr(a); nm.to_pair_projected_q7_8_llr(b);
   std::cout<<"V"; for(int i=0;i<NM_N_QUBIT;i++) std::cout<<" "<<a[i]; std::cout<<" |"; for(int i=0;i<NM_N_QUBIT;i++) std::cout<<" "<<b[i]; std::cout<<"\n"; }
  else { uint32_t h[NM_N_STATES]; for(int s=0;s<NM_N_STATES;s++) in>>h[s]; std::cout<<"H";
   for(int it: {20,22,300}){ NoiseModel nm; nm.init(); HistogramLBFGSSolver sol; sol.fit_histogram(nm,h,it);
    int16_t b[NM_N_QUBIT]; nm.to_pair_projected_q7_8_llr(b); std::cout<<" |";
    for(int k=0;k<NM_N_PARAMS;k++) std::cout<<" "<<nm.theta_(k); for(int i=0;i<NM_N_QUBIT;i++) std::cout<<" "<<b[i]; }
   std::cout<<"\n"; } } }
