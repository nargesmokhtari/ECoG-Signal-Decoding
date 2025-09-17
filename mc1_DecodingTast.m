%% Step 1: Load ECoG and Motion Data 
clear; clc;

load('D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\ECoG.mat');
load('D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\Motion.mat');

%% Step 2: ECoG Preprocessing

fs_ecog = Fs;  % Sampling rate from loaded file

% Bandpass filter (0.5–200 Hz)
[b,a] = butter(4, [0.5 200]/(fs_ecog/2), 'bandpass');
ecog_filt = filtfilt(b,a,ECoG')';

% Notch filter to remove 60 Hz line noise
d = designfilt('bandstopiir','FilterOrder',2, ...
    'HalfPowerFrequency1',59,'HalfPowerFrequency2',61, ...
    'DesignMethod','butter','SampleRate',fs_ecog);
ecog_clean = filtfilt(d, ecog_filt')';

ECoG = ecog_clean;


if ~exist('Right_Wrist','var') || ~exist('Left_Wrist','var')
    error('Both Right_Wrist and Left_Wrist must be loaded.');
end

min_len = min(size(Right_Wrist,1), size(Left_Wrist,1));
Right_Wrist = Right_Wrist(1:min_len,:);
Left_Wrist  = Left_Wrist(1:min_len,:);

%% Step 3: Frequenct Bands and Parameters 
win_len_sec = 1.0; step_sec = 0.1; order_AR = 20;
fs = Fs;
win_len = round(win_len_sec * fs);
step_len = round(step_sec * fs);

bands = {
    'delta',    [0.3 5];
    'theta',    [5 15];
    'beta',     [15 30];
    'gamma1',   [30 50];
    'gamma2',   [50 100];
    'Y3',       [100 200];
    'hfECoG',   [200 400]
};

nBands = size(bands,1);
nChannels = size(ECoG,2);
nSamples = size(ECoG,1);
nWin = floor((nSamples - win_len) / step_len);

% Feature Extraction - Log Power Spectrum
features = zeros(nWin, nChannels * nBands);
for w = 1:nWin
    idx = (1:win_len) + (w-1)*step_len;
    segment = ECoG(idx, :);
    segment_car = segment - mean(segment, 2);
    for ch = 1:nChannels
        x = segment_car(:, ch);
        [ar_coeffs, noise_var] = aryule(x, order_AR);
        [h, f] = freqz(sqrt(noise_var), ar_coeffs, 512, fs);
        psd = abs(h).^2;
        for b = 1:nBands
            band = bands{b,2};
            freq_idx = f >= band(1) & f <= band(2);
            bp = mean(psd(freq_idx));
            features(w, (ch-1)*nBands + b) = log10(bp + eps);
        end
    end
end

%% Step 4: Interpolate Motion Data
feature_time = ((1:nWin)*step_len + win_len/2) / fs;
motion_time = (0:min_len-1)/Fsm;
rw = interp1(motion_time, Right_Wrist, feature_time, 'linear', 'extrap');
lw = interp1(motion_time, Left_Wrist, feature_time, 'linear', 'extrap');

%% Step 5: Compute Movement States
vel_R = [0; sqrt(sum(diff(rw).^2,2)) * Fsm];
vel_L = [0; sqrt(sum(diff(lw).^2,2)) * Fsm];
thresh_R = mean(vel_R) + std(vel_R);
thresh_L = mean(vel_L) + std(vel_L);

state = zeros(length(vel_R),1);
for i = 1:length(state)
    if vel_R(i) > thresh_R && vel_L(i) <= thresh_L
        state(i) = 1;  % RH
    elseif vel_L(i) > thresh_L && vel_R(i) <= thresh_R
        state(i) = -1; % LH
    else
        state(i) = 0;  % Idle
    end
end

%% Step 6: Feature Normalization
valid_idx = ~any(isnan(rw),2);
features_valid = features(valid_idx,:);
state_valid = state(valid_idx);
rw_valid = rw(valid_idx,:);

[X_z, mu, sigma] = zscore(features_valid);

%% Step 7: Estimate P(x|k) and P(k) per state
states = unique(state_valid);
K = numel(states);
px_given_k = cell(K,1); prior_k = zeros(K,1);
mu_k = cell(K,1); cov_k = cell(K,1);
for i = 1:K
    k = states(i);
    idx = state_valid == k;
    Xk = X_z(idx,:);
    mu_k{i} = mean(Xk);
    cov_k{i} = cov(Xk);
    prior_k(i) = size(Xk,1) / size(X_z,1);
end

%% Step 8: Estimate f_k(x) = linear regression per state and direction
W_k = cell(K,3); % 3 directions
for i = 1:K
    k = states(i);
    idx = state_valid == k;
    for d = 1:3
        Yk = rw_valid(idx,d);
        Xk = X_z(idx,:);
        W_k{i,d} = regress(Yk, [ones(size(Xk,1),1) Xk]);
    end
end

%% Step 9: Predict via Probabilistic Model
X_test_z = X_z; 
nTest = size(X_test_z,1);
Y_pred = zeros(nTest,3);

for t = 1:nTest
    x = X_test_z(t,:);
    probs = zeros(K,1); fks = zeros(K,3);
    for i = 1:K
        p = mvnpdf(x, mu_k{i}, cov_k{i}) * prior_k(i);
        probs(i) = p;
        for d = 1:3
            fks(i,d) = [1 x] * W_k{i,d};
        end
    end
    probs = probs / sum(probs);
    Y_pred(t,:) = sum(fks .* probs, 1);
end

%% Step 10: Evaluate
true_vals = rw_valid;
titles = {'X','Y','Z'};
for d = 1:3
    rmse = sqrt(mean((true_vals(:,d) - Y_pred(:,d)).^2));
    nrmse = rmse / (max(true_vals(:,d)) - min(true_vals(:,d)));
    corr_val = corr(true_vals(:,d), Y_pred(:,d));
    fprintf('Direction %s → RMSE: %.3f | nRMSE: %.3f | Corr: %.3f\n', titles{d}, rmse, nrmse, corr_val);
end

%% Step 11: Mutual Information Analysis (per direction)
fprintf('\n--- Mutual Information per Channel, Band, and Direction ---\n');
MIx = zeros(nChannels, nBands);
MIy = zeros(nChannels, nBands);
MIz = zeros(nChannels, nBands);

for ch = 1:nChannels
    for b = 1:nBands
        feat_idx = (ch-1)*nBands + b;
        x = features_valid(:, feat_idx);
        % Normalize wrist data per direction
        yx = normalize(rw_valid(:,1));
        yy = normalize(rw_valid(:,2));
        yz = normalize(rw_valid(:,3));

        MIx(ch,b) = mutualinfo(x, yx, 10);
        MIy(ch,b) = mutualinfo(x, yy, 10);
        MIz(ch,b) = mutualinfo(x, yz, 10);
    end
end

% Plot MI heatmaps per direction
figure;
subplot(1,3,1); imagesc(MIx); colorbar; title('MI - X'); xlabel('Band'); ylabel('Channel'); set(gca,'XTick',1:nBands,'XTickLabel',bands(:,1));
subplot(1,3,2); imagesc(MIy); colorbar; title('MI - Y'); xlabel('Band'); set(gca,'XTick',1:nBands,'XTickLabel',bands(:,1));
subplot(1,3,3); imagesc(MIz); colorbar; title('MI - Z'); xlabel('Band'); set(gca,'XTick',1:nBands,'XTickLabel',bands(:,1));

%% Step 12: Plot Predicted vs True Position
for d = 1:3
    figure;
    plot(true_vals(:,d), 'k', 'DisplayName', 'True'); hold on;
    plot(Y_pred(:,d), 'r', 'DisplayName', 'Predicted');
    legend;
    xlabel('Time'); ylabel(sprintf('%s Position', titles{d}));
    title(sprintf('Predicted vs True for %s', titles{d}));
    grid on;
end

%% Step 13: 3D Trajectory Plot
ds = 200; 
true_ds = true_vals(1:ds:end, :);
pred_ds = Y_pred(1:ds:end, :);

figure;

plot3(true_ds(:,1), true_ds(:,2), true_ds(:,3), 'LineWidth', 1); hold on;
plot3(pred_ds(:,1), pred_ds(:,2), pred_ds(:,3), 'LineWidth', 1);

xlabel('X');
ylabel('Y');
zlabel('Z');
title('3D Wrist Trajectory', 'FontWeight','bold', 'FontSize', 14);
legend('True', 'Predicted');
grid on;
axis equal;

%% Step 14: PLSR Prediction
ncomp = 5; 
Y_pls = zeros(nTest, 3);
for d = 1:3
    [~, ~, ~, ~, beta] = plsregress(X_z(:,1:end), rw_valid(:,d), ncomp);
    Y_pls(:,d) = [ones(nTest,1) X_z] * beta;
end

% Kalman Filtering on PLSR
A = eye(3); C = eye(3); Q = 0.01 * eye(3); R = 0.1 * eye(3);
xk = Y_pls(1,:)'; Pk = eye(3); Y_kalman = zeros(size(Y_pls));
for t = 1:size(Y_pls,1)
    xk = A * xk;
    Pk = A * Pk * A' + Q;
    y = Y_pls(t,:)';
    K = Pk * C' / (C * Pk * C' + R);
    xk = xk + K * (y - C * xk);
    Pk = (eye(3) - K * C) * Pk;
    Y_kalman(t,:) = xk';
end

figure;
plot(rw_valid(:,1), 'k', 'DisplayName','True X'); hold on;
plot(Y_kalman(:,1), 'r', 'DisplayName','Kalman X');
legend; title('Comparison - X Axis');

%% Mutual Information Helper Function
function mi = mutualinfo(x, y, nbins)
% Computes mutual information between vectors x and y using histogram binning
% Inputs:
%   x, y   - data vectors (must be same length)
%   nbins  - number of histogram bins (default = 10)

    if nargin < 3
        nbins = 10;
    end
    x = double(x(:));
    y = double(y(:));

    % Validate inputs
    if length(unique(x)) < 2 || length(unique(y)) < 2 || any(isnan(x)) || any(isnan(y))
        mi = 0;
        return;
    end

    xedges = linspace(min(x), max(x), nbins+1);
    yedges = linspace(min(y), max(y), nbins+1);

    if length(unique(xedges)) < 2 || length(unique(yedges)) < 2
        mi = 0;
        return;
    end

    try
        jointHist = histcounts2(x, y, xedges, yedges, 'Normalization', 'probability');
    catch
        mi = 0;
        return;
    end

    px = sum(jointHist, 2);
    py = sum(jointHist, 1);
    [PX, PY] = meshgrid(py, px);
    nz = jointHist > 0;
    mi = sum(jointHist(nz) .* log2(jointHist(nz) ./ PX(nz)));
end




