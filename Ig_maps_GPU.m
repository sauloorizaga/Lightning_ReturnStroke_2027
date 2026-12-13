%% Ig_maps_GPU.m
% Channel-base current I_g(t) from the closed-form solution:
%   Part A (CPU): I_g(t) for R = 0, 1, 3, 10 Ohm/m vs the TERS finite differences
%   Part B (GPU): maps of the peak current and the 10-90% rise time in the
%                 (tau_a, R) plane, with CPU vs GPU timing
%
% With V = U - U0 (channel at rest, top at the leader potential), only the odd
% modes enter the base current, and for t < L/nu
%   I_g(t) = 4/(L' L) * sum_{n odd} (h_n' * Vg)(t),
%   h_n'(t) = (p+ e^{p+ t} - p- e^{p- t})/(p+ - p-),   p+- = -b/2 +- sqrt(b^2/4 - lambda_n^2)
% The convolution is exact for piecewise linear Vg (one-step recursion).

clear; clc; close all;

%% Parameters (da Silva et al. 2026)
e0  = 8.85e-12;  mu0 = 4*pi*1e-7;
L   = 2000;                          % channel length [m]
rq  = 50;  rI = 5e-3;                % charge-sheath and current radii [m]
U0  = -10e6;                         % leader potential [V]
C   = 2*pi*e0/log(L/rq);             % capacitance per unit length [F/m]
Lp  = mu0/2/pi*log(L/rI);            % inductance per unit length [H/m]
nu  = 1/sqrt(Lp*C);                  % speed [m/s]
Z   = sqrt(Lp/C);                    % impedance [Ohm]
N   = 400*4;                           % number of modes (odd ones are used)
tEnd = 12e-6;                        % final time [s], below L/nu = 12.5 us   % NEW: 12 us
FS  = 18;                            % font size for all figures

fprintf('L'' = %.2f uH/m, C = %.2f pF/m, nu = %.3e m/s, Z = %.1f Ohm, Ip = %.1f kA\n\n', ...
    Lp*1e6, C*1e12, nu, Z, -U0/Z/1e3);

%% ===================== Part A: I_g(t), closed form vs TERS =====================
Rlist = [0 1 3 10];
tauA  = 1e-7;                        % attachment time [s]
Vg    = @(t) -U0*(1 - exp(-t/tauA)).*(t > 0);

figure(1); clf; hold on;
cols = lines(numel(Rlist)); h = gobjects(numel(Rlist),1);
fprintf('  R  | peak CF [kA] | peak FD [kA] | max|CF - FD|/Ip\n');
for iR = 1:numel(Rlist)
    R = Rlist(iR);
    % closed form
    dt = tauA/20;  Nt = ceil(tEnd/dt);  dt = tEnd/Nt;  t = (0:Nt)*dt;
    Ig = Ig_closed_form(R, tauA, t, L, Lp, nu, N, U0, false);
    % TERS finite differences
    [tf, Igf] = ters_fd_Ig(L, 1, 1e-10, Lp, C, R, nu, Vg, tEnd);
    Igi = interp1(t, Ig, tf);
    far = tf > 0.5e-6;
    fprintf('%4g | %12.2f | %12.2f | %15.2e\n', R, max(Ig)/1e3, max(Igf)/1e3, ...
        max(abs(Igi(far) - Igf(far)))/(-U0/Z));
    h(iR) = plot(t*1e6, Ig/1e3, '-', 'Color', cols(iR,:), 'LineWidth', 2);
    plot(tf(1:50:end)*1e6, Igf(1:50:end)/1e3, 'k--', 'LineWidth', 1);
end
grid on; set(gca, 'FontSize', FS);xlim([0 12])
xlabel('Time [\mus]', 'FontSize', FS); ylabel('Channel-base current [kA]', 'FontSize', FS);
legend(h, compose('R = %g \\Omega/m', Rlist), 'Location', 'northeast', 'FontSize', FS);
title('Closed form (color) vs TERS FD (--)', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;
exportgraphics(gcf, 'fig_Ig.png', 'Resolution', 300);

%% ===================== Part B: maps in the (tau_a, R) plane =====================
nR = 200;  nT = 200;
Rv   = linspace(0.1, 10, nR);        % resistance [Ohm/m]
tauv = logspace(log10(0.05e-6), log10(2e-6), nT);   % attachment time [s]
[TT, RR] = meshgrid(tauv, Rv);       % nR x nT
Rc = RR(:).';  Tc = TT(:).';         % 1 x K cases
dt = min(tauv)/20;  Nt = ceil(tEnd/dt);  dt = tEnd/Nt;  t = (0:Nt)*dt;
fprintf('\nMap: %d cases, %d odd modes, %d time steps\n', numel(Rc), N/2, Nt);

%We can comment out the block below for not using CPU
% tic;  IgC = Ig_map(Rc, Tc, t, L, Lp, nu, N, U0, false);  tCPU = toc;
% fprintf('CPU: %.1f s\n', tCPU);
% if true   % NEW: force the GPU run
%     tic;  IgG = Ig_map(Rc, Tc, t, L, Lp, nu, N, U0, true);  wait(gpuDevice);  tGPU = toc;
%     IgG = gather(IgG);
%     fprintf('GPU: %.1f s  (%s), speedup %.1fx, max diff %.1e A\n', tGPU, gpuDevice().Name, ...
%         tCPU/tGPU, max(abs(IgG(:) - IgC(:))));
% end

%GPU only
% ---- GPU only (N = 800 run) ----                                       % NEW
tCPU = NaN;                                                              % NEW
tic;  IgG = Ig_map(Rc, Tc, t, L, Lp, nu, N, U0, true);  wait(gpuDevice);  tGPU = toc;   % NEW
IgG = gather(IgG);                                                       % NEW
fprintf('GPU: %.1f s  (%s)\n', tGPU, gpuDevice().Name);                  % NEW
IgC = IgG;    





% peak and 10-90% rise time for each case
K = numel(Rc);  pk = zeros(1,K);  tr = zeros(1,K);  tf50 = NaN(1,K);
for k = 1:K
    [pk(k), ip] = max(IgC(:,k));
    y  = IgC(1:ip,k);  tt = t(1:ip);
    tr(k) = first_crossing(tt, y, 0.9*pk(k)) - first_crossing(tt, y, 0.1*pk(k));
    yd = IgC(ip:end,k);  td = t(ip:end);                       % NEW: decay after the peak
    jd = find(yd <= 0.5*pk(k), 1);
    if ~isempty(jd)                                            % NEW: time from peak to 50% of peak
        t50 = td(jd-1) + (0.5*pk(k) - yd(jd-1))*(td(jd) - td(jd-1))/(yd(jd) - yd(jd-1));
        tf50(k) = t50 - t(ip);
    end
end
pk = reshape(pk, nR, nT);  tr = reshape(tr, nR, nT);  tf50 = reshape(tf50, nR, nT);

figure(2); clf;
contourf(tauv*1e6, Rv, pk/1e3, 20, 'LineColor', 'none'); colorbar;
set(gca, 'XScale', 'log', 'FontSize', FS);
xlabel('\tau_a [\mus]', 'FontSize', FS); ylabel('R [\Omega/m]', 'FontSize', FS);
title('Peak channel-base current [kA]', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_map_peak.png', 'Resolution', 300);

figure(3); clf;
contourf(tauv*1e6, Rv, tr*1e6, 20, 'LineColor', 'none'); colorbar;
set(gca, 'XScale', 'log', 'ColorScale', 'log', 'FontSize', FS);   % NEW: log color scale
xlabel('\tau_a [\mus]', 'FontSize', FS); ylabel('R [\Omega/m]', 'FontSize', FS);
title('10-90% rise time [\mus]', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_map_risetime.png', 'Resolution', 300);

% NEW: fall-time map (white: I_g stays above 50% of the peak up to tEnd)
figure(4); clf;
contourf(tauv*1e6, Rv, tf50*1e6, 20, 'LineColor', 'none'); colorbar;
set(gca, 'XScale', 'log', 'FontSize', FS, 'Color', 'w');
xlabel('\tau_a [\mus]', 'FontSize', FS); ylabel('R [\Omega/m]', 'FontSize', FS);
title('Peak to 50% fall time [\mus]', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_map_falltime.png', 'Resolution', 300);
fprintf('Fall time: %d of %d cases stay above 50%% of the peak up to %.0f us (white)\n', ...
    sum(isnan(tf50(:))), numel(tf50), tEnd*1e6);

save('Ig_maps.mat', 'Rv', 'tauv', 'pk', 'tr', 'tf50', 'tCPU');

%% ======================================================================
%%                           LOCAL FUNCTIONS
%% ======================================================================

function Ig = Ig_closed_form(R, tauA, t, L, Lp, nu, N, U0, useGPU)
% I_g(t) for one case (row vector).
    Ig = Ig_map(R, tauA, t, L, Lp, nu, N, U0, useGPU).';
    if useGPU, Ig = gather(Ig); end
end

function Ig = Ig_map(Rc, Tc, t, L, Lp, nu, N, U0, useGPU)
% I_g(t) for K cases at once: Rc, Tc are 1 x K; output is Nt x K.
    n   = (1:2:N).';                                  % odd modes
    lam2 = (nu*n*pi/L).^2;                            % lambda_n^2
    b   = Rc/Lp;                                      % 1 x K
    d   = sqrt(complex(b.^2/4 - lam2));               % M x K
    p1  = -b/2 + d;  p2 = -b/2 - d;
    crit = abs(p1 - p2) < 1e-7*abs(p1);               % critical damping: smooth limit
    p2(crit) = p1(crit)*(1 + 1e-6);
    dp  = p1 - p2;
    dt  = t(2) - t(1);
    [E1, a1, c1] = step_coeffs(p1, dt);
    [E2, a2, c2] = step_coeffs(p2, dt);
    w1 = p1./dp;  w2 = p2./dp;
    if useGPU
        E1 = gpuArray(E1); a1 = gpuArray(a1); c1 = gpuArray(c1);
        E2 = gpuArray(E2); a2 = gpuArray(a2); c2 = gpuArray(c2);
        w1 = gpuArray(w1); w2 = gpuArray(w2); Tc = gpuArray(Tc);
    end
    Nt = numel(t);  K = numel(Rc);
    J1 = zeros(size(E1), 'like', E1);  J2 = J1;
    Ig = zeros(Nt, K, 'like', real(E1));
    Vg = @(s) -U0*(1 - exp(-s./Tc)).*(s > 0);         % 1 x K
    Pold = Vg(t(1));
    for j = 1:Nt-1
        Pnew = Vg(t(j+1));
        J1 = E1.*J1 + a1.*Pold + c1.*Pnew;            % int_0^t e^{p+(t-s)} Vg(s) ds
        J2 = E2.*J2 + a2.*Pold + c2.*Pnew;            % int_0^t e^{p-(t-s)} Vg(s) ds
        Ig(j+1,:) = 4/(Lp*L)*real(sum(w1.*J1 - w2.*J2, 1));
        Pold = Pnew;
    end
end

function tc = first_crossing(t, y, level)
% First time at which y reaches level (linear interpolation).
    j  = find(y >= level, 1);
    if j == 1, tc = t(1); return; end
    tc = t(j-1) + (level - y(j-1))*(t(j) - t(j-1))/(y(j) - y(j-1));
end

function [E, a, c] = step_coeffs(pp, dt)
% One-step weights:  J_{j+1} = E J_j + a P_j + c P_{j+1}  (from LIGHTNING_FIXED_2027)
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

function [t, Ig] = ters_fd_Ig(L, dz, dt, Lp, C, R0, nu, Vgf, tEnd)
% TERS finite differences (two passes, constant R); returns the base current.
    zI = 0:dz:L;  Nz = numel(zI);
    V = zeros(1, Nz-1);  I = zeros(1, Nz);
    t = 0:dt:tEnd;  Nt = numel(t);  Ig = zeros(1, Nt);
    a = dt*R0/2/Lp;
    for k = 1:Nt
        imax = min(ceil(t(k)*nu/dz), Nz-1);
        Io = I;  Vo = V;
        V(1) = Vgf(t(k));
        for i = 2:imax
            I(i) = I(i)*(1-a)/(1+a) - dt/Lp*(V(i)-V(i-1))/dz/(1+a);
            V(i) = V(i) - dt/C*(I(i+1)-I(i))/dz;
        end
        I(1) = I(2);
        for i = 2:imax
            I(i) = Io(i)*(1-a)/(1+a) - dt/Lp*(V(i)-V(i-1))/dz/(1+a);
            V(i) = Vo(i) - dt/C*(I(i+1)-I(i))/dz;
        end
        I(1) = I(2);
        Ig(k) = I(1);
    end
end