%% benchmark_TERS_closed_form.m
% Closed-form modal solution vs the TERS model of da Silva et al. (2026),
% Rev. Geophys., code: https://github.com/open-lightning-models/ters1
% Everything in one script: TERS finite differences (constant R), the TERS
% Bessel solution (semi-infinite line), and the closed-form modal solution.
% Potential U = V + Vi (absolute), as saved by TERS.

clear; clc; close all;

%% Parameters (TERS defaults)
e0   = 8.85e-12;  mu0 = 4*pi*1e-7;
zmax = 2000;  dz = 1;           % channel length and FD step [m]
dtFD = 1e-10;                    % FD time step [s]
rq   = 50;    rI = 5e-3;         % charge-sheath and current radii [m]
Vi   = -10e6;                    % initial channel potential [V]
tauA = 1e-7;                     % attachment time [s]
C    = 2*pi*e0/log(zmax/rq);     % capacitance per unit length [F/m]
Lin  = mu0/2/pi*log(zmax/rI);    % inductance per unit length [H/m]
v    = 1/sqrt(Lin*C);            % speed [m/s]
Z    = sqrt(Lin/C);              % impedance [Ohm]

Rlist = [0 1 3 10];              % resistances [Ohm/m]
tsave = [2 6 10]*1e-6;           % comparison times [s]
N     = 400;                     % number of modes

Vgf = @(to) -Vi*(1 - exp(-to/tauA)).*(to>0);   % TERS ground condition (for V)

fprintf('C = %.2f pF/m, L = %.2f uH/m, v = %.3e m/s, Z = %.1f Ohm\n\n', C*1e12, Lin*1e6, v, Z);
fprintf('  R   |  t [us] | max|CF - FD|/|Vi| | max|CF - Bessel|/|Vi| | behind front: FD | Bessel\n');

zI = 0:dz:zmax;  zV = zI(1:end-1) + dz/2;
for iR = 1:numel(Rlist)
    R0 = Rlist(iR);
    b  = R0/Lin;

    %% 1) TERS finite differences
    tic;
    Ufd = ters_fd(zI, dz, dtFD, Lin, C, R0, v, Vgf, tsave) + Vi;   % (Nz-1) x Nt
    tFD = toc;

    %% 2) TERS Bessel solution (semi-infinite line)
    Ubs = ters_bessel(zV, tsave, v, Z, Lin, R0, Vgf) + Vi;

    %% 3) Closed-form modal solution, same problem written for U
    f  = @(x) Vi*ones(size(x));
    g  = @(x) zeros(size(x));
    P0 = @(t) Vi*exp(-t/tauA);           % U(0,t) = Vi + Vgf(t)
    PL = @(t) Vi*ones(size(t));          % top at Vi (front does not reach it before zmax/v)
    tic;
    tEnd = max(tsave);
    dt   = min(tauA/20, tEnd/2000);  Nt = ceil(tEnd/dt);  dt = tEnd/Nt;  t = (0:Nt)*dt;
    n    = (1:N).';
    T    = modal_solution(n, zmax, v, b, t, P0, PL, f, g);
    S    = sin(pi*zV(:)*n.'/zmax);
    Ucf  = eval_u(tsave, t, T, S, ones(N,1), zV, zmax, P0, PL);
    tCF  = toc;

    for k = 1:numel(tsave)
        far = zV(:) < v*tsave(k) - 50;   % points more than 50 m behind the front
        fprintf('%5g | %7.1f | %17.2e | %21.2e | %13.2e | %13.2e\n', R0, tsave(k)*1e6, ...
            max(abs(Ucf(:,k) - Ufd(:,k)))/abs(Vi), max(abs(Ucf(:,k) - Ubs(:,k)))/abs(Vi), ...
            max(abs(Ucf(far,k) - Ufd(far,k)))/abs(Vi), max(abs(Ucf(far,k) - Ubs(far,k)))/abs(Vi));
    end
    fprintf('      time: FD %.1f s, closed form %.2f s\n', tFD, tCF);

% Figure
    figure(iR); clf; hold on;
    cols = lines(numel(tsave)); h = gobjects(numel(tsave),1);
    for k = 1:numel(tsave)
        h(k) = plot(Ucf(:,k), zV, '-', 'Color', cols(k,:), 'LineWidth', 1.6);
        plot(Ufd(:,k), zV, 'k--', 'LineWidth', 0.9);
        plot(Ubs(:,k), zV, 'k:',  'LineWidth', 1.2);
    end
    set(gca, 'XDir', 'reverse', 'FontSize', 18); ylim([0 zmax]); grid on;     % NEW: FontSize 18
    xlabel('Potential [V]', 'FontSize', 18); ylabel('Height [m]', 'FontSize', 18);   % NEW
    legend(h, compose('t = %.1f \\mus', tsave*1e6), 'Location', 'southwest', 'FontSize', 18);   % NEW
    title(sprintf('R = %g \\Omega/m: closed form (color), TERS FD (--), Bessel (:)', R0), 'FontSize', 18);   % NEW
    drawnow;
    exportgraphics(gcf, sprintf('fig_valid_R%g.png', R0), 'Resolution', 300);   % NEW: save each panel
end

%% ======================================================================
%%                           LOCAL FUNCTIONS
%% ======================================================================

function Vs = ters_fd(zI, dz, dt, L, C, R0, v, Vgf, tsave)
% TERS finite-difference scheme (da Silva et al. 2026, Eqs. 17-18), copied
% from ters.m with its two passes (predictor/corrector) and constant R.
% The second pass is what makes V^{k+1} use the updated current I^{k+1}.
    Nz = numel(zI);
    V  = zeros(1, Nz-1);  I = zeros(1, Nz);
    tmax = max(tsave);  t = 0:dt:tmax;  Nt = numel(t);
    Vs = zeros(Nz-1, numel(tsave));  ks = 1;
    a  = dt*R0/2/L;                  % = dt*(R + Ro)/4/L for constant R
    for k = 1:Nt
        imax = min(ceil(t(k)*v/dz), Nz-1);
        Io = I;  Vo = V;
        V(1) = Vgf(t(k));
        % First half step
        for i = 2:imax
            I(i) = I(i)*(1-a)/(1+a) - dt/L*(V(i)-V(i-1))/dz/(1+a);
            V(i) = V(i) - dt/C*(I(i+1)-I(i))/dz;
        end
        I(1) = I(2);
        % Second half step
        for i = 2:imax
            I(i) = Io(i)*(1-a)/(1+a) - dt/L*(V(i)-V(i-1))/dz/(1+a);
            V(i) = Vo(i) - dt/C*(I(i+1)-I(i))/dz;
        end
        I(1) = I(2);
        if ks <= numel(tsave) && t(k) >= tsave(ks)
            Vs(:,ks) = V.';  ks = ks + 1;
        end
    end
end

function Vs = ters_bessel(zV, tsave, v, Z, L, R0, Vgf)
% TERS analytical solution for constant R on a semi-infinite line.
    mbesseli1 = @(ro) besseli(1,ro)./max(ro,1e-30).*(ro>0) + 0.5.*(ro==0);
    Vs = zeros(numel(zV), numel(tsave));
    for k = 1:numel(tsave)
        tk = tsave(k);
        for i = 1:numel(zV)
            if zV(i) > v*tk, continue; end
            Va = Vgf(tk - zV(i)/v);
            if R0 > 0
                tauR = 2*L/R0;
                s    = linspace(0, zV(i) - v*tk, 300);
                ts   = -s/v;
                rho  = sqrt(tk^2 - (zV(i) - s).^2/v^2)/tauR;
                integ = (tk.*mbesseli1(rho)/tauR + besseli(0,rho)).*Vgf(ts);
                Va = Va*exp(-tk/tauR) - trapz(s, integ)/tauR/v*exp(-tk/tauR);
            end
            Vs(i,k) = Va;
        end
    end
end

function T = modal_solution(n, L, v, b, t, P0, PL, f, g)
% Modal coefficients T_n(t) on the uniform time grid t (t(1) = 0).
    n  = n(:);  N = numel(n);  dt = t(2) - t(1);
    k2 = (v*n*pi/L).^2;
    c0 = 2./(n*pi);                  % sine coefficients of (1 - x/L)
    cL = 2*(-1).^(n+1)./(n*pi);      % sine coefficients of x/L

    % Sine coefficients of f and g (trapezoidal rule)
    M  = max(20001, 40*max(n) + 1);
    xq = linspace(0, L, M);
    w  = (L/(M-1))*ones(1, M);  w([1 end]) = w([1 end])/2;
    fx = w.*f(xq);  gx = w.*g(xq);
    fn = zeros(N,1);  gn = zeros(N,1);
    for i = 1:N
        s = sin(n(i)*pi*xq/L);
        fn(i) = (2/L)*sum(fx.*s);
        gn(i) = (2/L)*sum(gx.*s);
    end

    % Poles: complex square root => handles all regimes
    d  = sqrt(complex(b^2/4 - k2));
    p1 = -b/2 + d;
    p2 = -b/2 - d;
    crit = abs(p1 - p2) < 1e-7*abs(p1);       % critical case: smooth limit
    p2(crit) = p1(crit)*(1 + 1e-6);
    dp = p1 - p2;

    % Homogeneous part: y_h = A e^{p1 t} + B e^{p2 t}, y(0)=f_n, y'(0)=g_n
    A = (gn - p2.*fn)./dp;
    B = (p1.*fn - gn)./dp;

    [E1, a1, e1] = step_coeffs(p1, dt);
    [E2, a2, e2] = step_coeffs(p2, dt);

    P0t = P0(t(:).');  PLt = PL(t(:).');
    J01 = complex(zeros(N,1));  J02 = J01;  JL1 = J01;  JL2 = J01;
    Nt  = numel(t);
    T   = zeros(N, Nt);
    T(:,1) = fn - c0*P0t(1) - cL*PLt(1);
    for j = 1:Nt-1
        % J = int_0^t exp(p (t - s)) P(s) ds, exact for piecewise linear P
        J01 = E1.*J01 + a1*P0t(j) + e1*P0t(j+1);
        J02 = E2.*J02 + a2*P0t(j) + e2*P0t(j+1);
        JL1 = E1.*JL1 + a1*PLt(j) + e1*PLt(j+1);
        JL2 = E2.*JL2 + a2*PLt(j) + e2*PLt(j+1);
        tj  = t(j+1);
        yh  = real(A.*exp(p1*tj) + B.*exp(p2*tj));
        hP0 = real((J01 - J02)./dp);            % (h_n * P0)(t)
        hPL = real((JL1 - JL2)./dp);            % (h_n * PL)(t)
        T(:,j+1) = yh + k2.*(c0.*hP0 + cL.*hPL) - c0*P0t(j+1) - cL*PLt(j+1);
    end
end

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

function U = eval_u(tq, t, T, S, sig, x, L, P0, PL)
% u(x, tq) on the grid x; tq may be a vector (one column per time).
    dt = t(2) - t(1);
    it = min(max(round(tq/dt) + 1, 1), numel(t));
    tg = t(it);
    x  = x(:);
    U  = (1 - x/L)*P0(tg) + (x/L)*PL(tg) + S*(sig.*T(:,it));
end