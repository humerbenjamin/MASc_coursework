function Jcost = cost3d(w)
%
%      Input:
%      wo - observations = truth + random error
%      hh - observation operator
%      wb - background state
%      Binv - inverse of background error cov matrix
%      rr - obs error variance
%     
%      Output:
%      cost - cost function
%      kcnt - 

global nobs tobs hh rrinv Binv wobs
global dt Tfinal wf wo

      wb = wf;
      innov = wo-hh*w;
      Jobs  = 0.5*innov'*rrinv*innov;
      bdif  = w-wb;
      Jbkg  = 0.5*bdif'*Binv*bdif;
      Jcost = Jbkg + Jobs;
