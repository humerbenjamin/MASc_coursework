function Jcost = cost(w) 
%
%      Input:
%      tobs - observation frequency
%      nobs - no of observation
%      wo - observations = truth + random error
%      hh - observation operator
%      wa - initial background state
%      Binv - inverse of background error cov matrix
%      rr - obs error variance
%     
%      Output:
%      cost - cost function
%      kcnt - 

global nobs tobs hh rrinv rrinvsq Binv wobs nobrep
global dt Tfinal wb
wi    = w;
wbin  = wb;
bdif  = wi-wbin;
% Complete and uncomment the following line
%Jbkg  = ??
Jcost = Jbkg;
it    = 1;

for t = dt:dt:Tfinal
%  --- get trajectory from initial state iterate---
   w = upwind ( w, t );

%  --- If obs available, add contribution to cost ---
   if ( mod(t,tobs) == 0),
      wo = wobs(1:nobs,it);
      innov = wo-hh*w;
      % Complete and uncomment the following line
      %Jobs  = ?? 
      Jcost = Jcost + Jobs;
      it = it + 1;
   end  

end   %  End Main Time Loop

