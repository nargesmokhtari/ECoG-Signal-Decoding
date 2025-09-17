%% Step 1: Load ECoG and Motion Data
clear; clc;

load('D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\ECoG.mat');
load('D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\Motion.mat');

if ~exist('Right_Wrist','var') || ~exist('Left_Wrist','var')
    error('Both Right_Wrist and Left_Wrist must be loaded.');
end

min_len = min(size(Right_Wrist,1), size(Left_Wrist,1));
Right_Wrist = Right_Wrist(1:min_len,:);
Left_Wrist  = Left_Wrist(1:min_len,:);

%% Step 2: Parameters 
win_len_sec = 1.0;
step_sec = 0.1;
fs = Fs;
win_len = round(win_len_sec * fs);
step_len = round(step_sec * fs);
nChannels = size(ECoG, 2);
nSamples = size(ECoG, 1);
nWin = floor((nSamples - win_len) / step_len);

%% Step 3: Prepare Features 
X_dl = zeros(nWin, win_len, nChannels);

for w = 1:nWin
    idx = (1:win_len) + (w-1)*step_len;
    segment = ECoG(idx, :) - mean(ECoG(idx, :), 2);  % CAR
    X_dl(w,:,:) = segment;
end

%% Normalize
X_flat = reshape(X_dl, nWin, []);
[X_flat, ~, ~] = zscore(X_flat);
X_dl = reshape(X_flat, nWin, win_len, nChannels);

%% Reshape for CNN: [time, channels, samples]
X_dl_reshaped = permute(X_dl, [2, 3, 1]);

%% Step 4: Interpolate Motion Labels 
motion_time = (0:min_len-1)/Fsm;
feature_time = ((1:nWin)*step_len + win_len/2) / fs;
Y_interp = interp1(motion_time, Right_Wrist, feature_time, 'linear', 'extrap');
Y_dl = Y_interp;

%% Step 5: Split Data 
nSamples = size(X_dl_reshaped, 3);
nTrain = round(0.7 * nSamples);

XTrain = X_dl_reshaped(:,:,1:nTrain);       % [time, channels, samples]
YTrain = Y_dl(1:nTrain, :);                 % [samples, 3]
XTest  = X_dl_reshaped(:,:,nTrain+1:end);
YTest  = Y_dl(nTrain+1:end, :);

fprintf('XTrain size: %s\n', mat2str(size(XTrain)));
fprintf('YTrain size: %s\n', mat2str(size(YTrain)));

%% Step 6: CNN
layers = [
    imageInputLayer([1000 64 1], 'Name','input', 'Normalization','none')

    convolution2dLayer([5 5], 32, 'Padding','same', 'Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')

    convolution2dLayer([3 3], 64, 'Padding','same', 'Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')

    globalAveragePooling2dLayer('Name','gap')
    fullyConnectedLayer(64, 'Name','fc1')
    reluLayer('Name','relu3')
    fullyConnectedLayer(3, 'Name','fc_out')  % Predict X, Y, Z
    regressionLayer('Name','regression')
];

options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 32, ...
    'Shuffle','every-epoch', ...
    'Verbose',false, ...
    'Plots','training-progress');

XTrain = reshape(XTrain, [1000 64 1 size(XTrain,3)]);  % [1000 x 64 x 1 x N]
XTest  = reshape(XTest,  [1000 64 1 size(XTest,3)]);

%% Step 7: Train Network 
net = trainNetwork(XTrain, YTrain, layers, options);

%% Step 8: Predict 
YPred = predict(net, XTest);

%% Step 9: Kalman Filter on Prediction 
A = eye(3); C = eye(3); Q = 0.01 * eye(3); R = 0.1 * eye(3);
xk = YPred(1,:)'; Pk = eye(3);
kalman_pred = zeros(size(YPred));

for t = 1:size(YPred,1)
    xk = A * xk;
    Pk = A * Pk * A' + Q;
    y = YPred(t,:)';
    K = Pk * C' / (C * Pk * C' + R);
    xk = xk + K * (y - C * xk);
    Pk = (eye(3) - K * C) * Pk;
    kalman_pred(t,:) = xk';
end

%% Step 10: Evaluate 
titles = {'X','Y','Z'};
fprintf('\n=== CNN + Kalman Performance ===\n');
for d = 1:3
    true_vals = YTest(:,d);
    pred_vals = kalman_pred(:,d);
    rmse = sqrt(mean((true_vals - pred_vals).^2));
    corr_val = corr(true_vals, pred_vals);
    fprintf('Direction %s:\n  RMSE: %.3f | nRMSE: %.3f | Corr: %.3f\n', ...
        titles{d}, rmse, corr_val);
end