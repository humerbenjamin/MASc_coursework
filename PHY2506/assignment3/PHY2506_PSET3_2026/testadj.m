%       TESTADJ
%
%       tests adjoint code for upwind.m (upwindad.m)
%
%       Tfinal        -  total intergration time
%       CN            -  Courant number
%
%
%                                            Default values
%                                            --------------
%       Total time of integration        -     1 time unit
%       Courant number                   -     1
%
echo on
%  Define length of assimilation

Tfinal=1;

%  Define model parameters

dt   = 0.05;        dx   = 0.20;% 0.05 %0.20;
La   = -2;          Lb   = 2;
x    = La:dx:Lb-dx;
jdim = size(x,2);
wt   = zeros(jdim,1);
wtf  = zeros(jdim,1);
wti  = zeros(jdim,1);

%
%  Define advection-diffusion eq parameters
%

CN = 0.95;
U  = CN * dx / dt; %  Advection speed
MU = 0;            %  Diffusion coefficient

global Courant_Number Diffusivity
Courant_Number  = CN;  % U  * dt / dx
Diffusivity     = MU * dt / (dx*dx);

% Build initial condition

wt = sqrwv ( x, La, Lb )

%  Test adjoint of each time step
echo off

format long;
for t = dt:dt:Tfinal
    wti = wt;
    wt  = upwind ( wt, t );  
    wtf = wt;
    wta = upwindad ( wtf, t );
    lhs = wti'*wta;
    rhs = wtf'*wtf;
    disp (num2str([lhs rhs],15));
end   

echo on
% Test adjoint of full model run
echo off

% --- forward code ---
wt = sqrwv ( x, La, Lb );
wti = wt;
for t = dt:dt:Tfinal
    wt = upwind ( wt, t );  
end   
wtf = wt;

% --- adjoint code ---
wt = wtf;
for t = Tfinal:-dt:dt
    wt = upwindad ( wt, t );  
end   
wta = wt;

echo on
% --- adjoint test, Problem 4a ---
% for Y = L X the adjoint is X* = L* Y
% The adjoint test checks that <Y,LX> = <L*Y,X>
% where lhs = <L*Y,X> and rhs = <Y,LX> 
%lhs = ??
%rhs = ??
disp (num2str([lhs rhs],15));

