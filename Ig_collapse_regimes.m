%% Ig_collapse_regimes.m
% Regimes of the channel-base current from the 40,000-case maps (Ig_maps.mat).
% Dimensionless parameter: theta = tau_a/tau_R = R tau_a/(2 L').
% Before the front reaches the channel top, the only time scales are tau_a and
% tau_R = 2L'/R, so I_p/I_p0, t_rise/tau_a and t_fall/tau_R depend on theta only.

clear; clc; close all;

%% Parameters (same as Ig_maps_GPU.m)
e0  = 8.85e-12;  mu0 = 4*pi*1e-7;
L   = 2000;  rq = 50;  rI = 5e-3;
U0  = -10e6;
C   = 2*pi*e0/log(L/rq);
Lp  = mu0/2/pi*log(L/rI);
Z   = sqrt(Lp/C);
Ip0 = -U0/Z;                          % peak current for R = 0 [A]
FS  = 18;                             % font size for all figures

load('Ig_maps.mat', 'Rv', 'tauv', 'pk', 'tr', 'tf50');
[TT, RR] = meshgrid(tauv, Rv);        % same layout as the maps
tauR  = 2*Lp./RR;                     % resistive time [s]
theta = TT./tauR;                     % tau_a / tau_R

fprintf('theta from %.2e to %.2e, %d cases\n', min(theta(:)), max(theta(:)), numel(theta));

%% Figure 1: peak current collapse
figure(1); clf;
scatter(theta(:), pk(:)/Ip0, 6, log10(RR(:)), 'filled');
set(gca, 'XScale', 'log', 'FontSize', FS); grid on; box on;
cb = colorbar; cb.Label.String = 'log_{10} R [\Omega/m]'; cb.FontSize = FS;
xlabel('\theta = \tau_a/\tau_R', 'FontSize', FS); ylabel('I_p / I_{p0}', 'FontSize', FS);
title('Peak current', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_collapse_peak.png', 'Resolution', 300);

%% Figure 2: rise time collapse
figure(2); clf;
scatter(theta(:), tr(:)./TT(:), 6, log10(RR(:)), 'filled');
set(gca, 'XScale', 'log', 'FontSize', FS); grid on; box on;
cb = colorbar; cb.Label.String = 'log_{10} R [\Omega/m]'; cb.FontSize = FS;
xlabel('\theta = \tau_a/\tau_R', 'FontSize', FS); ylabel('t_{rise} / \tau_a', 'FontSize', FS);
title('10-90% rise time', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_collapse_risetime.png', 'Resolution', 300);

%% Figure 3: fall time collapse
ok = ~isnan(tf50);
figure(3); clf;
scatter(theta(ok), tf50(ok)./tauR(ok), 6, log10(RR(ok)), 'filled');
set(gca, 'XScale', 'log', 'FontSize', FS); grid on; box on;
cb = colorbar; cb.Label.String = 'log_{10} R [\Omega/m]'; cb.FontSize = FS;
xlabel('\theta = \tau_a/\tau_R', 'FontSize', FS); ylabel('t_{fall} / \tau_R', 'FontSize', FS);
title('Peak to 50% fall time', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_collapse_falltime.png', 'Resolution', 300);

%% How good is the collapse? spread of each quantity at (almost) equal theta
edges = logspace(log10(min(theta(:))), log10(max(theta(:))), 41);
[~, ~, bin] = histcounts(theta(:), edges);
spread = @(q) max(accumarray(bin(bin>0 & ~isnan(q)), q(bin>0 & ~isnan(q)), [], @(v) max(v)-min(v)));
fprintf('Max spread within theta bins (40 bins): I_p/I_p0 %.2e, t_rise/tau_a %.2e, t_fall/tau_R %.2e\n', ...
    spread(pk(:)/Ip0), spread(tr(:)./TT(:)), spread(tf50(:)./tauR(:)));

%% Scaling law for the peak: I_p/I_p0 = 1/(1 + c*theta^q)
x   = theta(:);  y = pk(:)/Ip0;
fun = @(p) sum((y - 1./(1 + p(1)*x.^p(2))).^2);
p   = fminsearch(fun, [1 1]);
yfit = 1./(1 + p(1)*x.^p(2));
fprintf('Fit I_p/I_p0 = 1/(1 + %.3f theta^%.3f), max error %.2e, rms error %.2e\n', ...
    p(1), p(2), max(abs(y - yfit)), sqrt(mean((y - yfit).^2)));
figure(1); hold on;
th = logspace(log10(min(x)), log10(max(x)), 200);
plot(th, 1./(1 + p(1)*th.^p(2)), 'k-', 'LineWidth', 2);
drawnow;  exportgraphics(gcf, 'fig_collapse_peak.png', 'Resolution', 300);

%% Figure 4: regime diagram on the peak-current map
figure(4); clf;
contourf(tauv*1e6, Rv, pk/1e3, 20, 'LineColor', 'none'); colorbar; hold on;
tline = linspace(min(tauv), max(tauv), 200);
for th0 = [0.1 1]
    Rline = 2*Lp*th0./tline;                         % theta = th0  ->  R = 2 L' theta / tau_a
    keep  = Rline >= min(Rv) & Rline <= max(Rv);
    plot(tline(keep)*1e6, Rline(keep), 'w--', 'LineWidth', 2.5);
end
set(gca, 'XScale', 'log', 'FontSize', FS);
xlabel('\tau_a [\mus]', 'FontSize', FS); ylabel('R [\Omega/m]', 'FontSize', FS);
title('Peak current [kA], \theta = 0.1 and 1', 'FontSize', FS);
set(gcf, 'WindowStyle', 'normal', 'Units', 'inches', 'Position', [1 1 7 5.25]);
drawnow;  exportgraphics(gcf, 'fig_regimes.png', 'Resolution', 300);

save('Ig_collapse.mat', 'theta', 'p');
