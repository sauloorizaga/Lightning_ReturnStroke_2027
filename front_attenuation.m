%% front_attenuation.m
% Attenuation of the current front with height, from the closed-form modal
% solution, compared with exp(-x/Lambda), Lambda = 2 Z0 / R.
% The front carries the jump of dV/dt: at arrival, dV/dt = exp(-x/Lambda) |U0|/tau_a.

clear; clc; close all;

%% Parameters (same as the TERS comparison)
e0  = 8.85e-12;  mu0 = 4*pi*1e-7;
L   = 2000;                          % channel length [m]
rq  = 50;   rI = 5e-3;               % charge-sheath and current radii [m]
U0  = -10e6;                         % initial channel potential [V]
tauA = 1e-7;                         % attachment time [s]
C   = 2*pi*e0/log(L/rq);             % capacitance per unit length [F/m]
Lp  = mu0/2/pi*log(L/rI);            % inductance per unit length [H/m]
nu  = 1/sqrt(Lp*C);                  % speed [m/s]
Z0  = sqrt(Lp/C);                    % impedance [Ohm]

Rlist = [1 3 10];                    % resistances [Ohm/m]
N     = 1600;                        % number of modes
xs    = (100:50:1700).';             % heights [m] (reached before tEnd)
tEnd  = 11e-6;  dt = 1e-9;           % fine time grid for dV/dt
t     = (0:round(tEnd/dt))*dt;  Nt = numel(t);

Vg = -U0*(1 - exp(-t/tauA));         % V = u - U0 at the base; top and initial V = 0
n  = (1:N).';
c0 = 2./(n*pi);                      % sine coefficients of (1 - x/L)
S  = sin(pi*xs*n.'/L);

FS = 18;  cols = lines(numel(Rlist));
figure(1); clf; hold on;
h = gobjects(numel(Rlist),1);
fprintf('R [Ohm/m] | Lambda = 2 Z0/R [m] | fitted Lambda [m]\n');

for iR = 1:numel(Rlist)
    R = Rlist(iR);  b = R/Lp;  Lam = 2*Z0/R;
    k2 = (nu*n*pi/L).^2;
    d  = sqrt(complex(b^2/4 - k2));
    p1 = -b/2 + d;  p2 = -b/2 - d;  dp = p1 - p2;
    [E1, a1, e1] = step_coeffs(p1, dt);
    [E2, a2, e2] = step_coeffs(p2, dt);

    % V(x,t) at the heights xs, by the exact one-step recursion
    J1 = complex(zeros(N,1));  J2 = J1;
    V  = zeros(numel(xs), Nt);
    for j = 1:Nt-1
        J1 = E1.*J1 + a1*Vg(j) + e1*Vg(j+1);
        J2 = E2.*J2 + a2*Vg(j) + e2*Vg(j+1);
        T  = k2.*c0.*real((J1 - J2)./dp) - c0*Vg(j+1);
        V(:,j+1) = (1 - xs/L)*Vg(j+1) + S*T;
    end

    % dV/dt at the arrival of the front (window of +-30 ns around x/nu)
    G = gradient(V, dt);
    A = zeros(numel(xs),1);
    for i = 1:numel(xs)
        w    = abs(t - xs(i)/nu) < 30e-9;
        A(i) = max(G(i,w))/(abs(U0)/tauA);
    end

    m  = A > 1e-6;                             % above round-off level
    pf = polyfit(xs(m), log(A(m)), 1);
    fprintf('%9g | %19.1f | %17.1f\n', R, Lam, -1/pf(1));

    h(iR) = semilogy(xs(m), A(m), 'o', 'Color', cols(iR,:), 'MarkerSize', 8, 'LineWidth', 1.5);
    xx = linspace(0, 1700, 200);
    semilogy(xx, exp(-xx/Lam), '--', 'Color', cols(iR,:), 'LineWidth', 2);
end

set(gca, 'YScale', 'log', 'FontSize', FS, 'LineWidth', 1); box on; grid on;
xlim([0 1700]);  ylim([1e-6 1.5]);
xlabel('Height x [m]', 'FontSize', FS);
ylabel('Front amplitude', 'FontSize', FS);
legend(h, compose('R = %g \\Omega/m', Rlist), 'Location', 'southwest', 'FontSize', FS);
title('Front attenuation: e^{-x/\Lambda}, \Lambda = 2Z_0/R', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_attenuation.png', 'Resolution', 300);

%% ======================================================================
function [E, a, c] = step_coeffs(pp, dt)
% One-step weights:  J_{j+1} = E J_j + a P_j + c P_{j+1}
    z = pp*dt;
    E = exp(z);
    phi1 = complex(zeros(size(z)));  phi2 = phi1;
    s  = abs(z) < 1e-3;
    zs = z(s);  zl = z(~s);  El = E(~s);
    phi1(~s) = (El - 1)./zl;
    phi2(~s) = (El - 1 - zl)./zl.^2;
    phi1(s)  = 1 + zs/2 + zs.^2/6 + zs.^3/24;
    phi2(s)  = 1/2 + zs/6 + zs.^2/24 + zs.^3/120;
    a = dt*(phi1 - phi2);
    c = dt*phi2;
end
