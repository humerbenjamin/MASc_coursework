function grd = gradcost3d(w)
%
%      Input:
%      wo - observations = truth + random error
%      hh - observation operator
%      Binv - inverse of background error cov matrix
%      rr - obs error variance
%     
%      Output:
%      cost - cost function
%      kcnt - 

global nobs tobs hh rrinv Binv wobs
global dt Tfinal wf wo

      bdif  = w-wf;
      innov = wo-hh*w;
      grd   = Binv*bdif - hh'*rrinv*innov;

