clc;
clear;

ecog_file = 'D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\ECoG.mat';
load(ecog_file);  

ecog = ECoG;
fs_ecog = Fs;
time = ECoG_time;
[num_samples, num_channels] = size(ecog);

fprintf('ECoG data loaded: %d samples, %d channels, Fs = %d Hz\n', num_samples, num_channels, fs_ecog);

% Plot ECoG signal channels [1 10 20]
channels_to_plot = [1 10 20];
segment_duration = 5;  % seconds
segment_samples = 1:segment_duration*fs_ecog;

figure;
hold on;
for i = 1:length(channels_to_plot)
    ch = channels_to_plot(i);
    plot(time(segment_samples), ecog(segment_samples, ch) + (i-1)*500, 'DisplayName', sprintf('Ch %d', ch));
end
xlabel('Time (s)'); ylabel('Amplitude + offset');
title('Raw ECoG Signals from Channels');
legend; grid on;

% Bandpass filter setup (example: beta band 13–30 Hz)
[b, a] = butter(4, [13 30]/(fs_ecog/2), 'bandpass');
beta_band = filtfilt(b, a, ecog);

% Compute bandpower in windows
win_len = fs_ecog * 0.25; % 250 ms
step = fs_ecog * 0.05;    % 50 ms
num_win = floor((num_samples - win_len)/step);
beta_power = zeros(num_win, num_channels);

for w = 1:num_win
    idx = (1:win_len) + (w-1)*step;
    seg = beta_band(idx, :);
    beta_power(w, :) = mean(seg.^2);
end

% Create time vector for features
feature_time = (0:num_win-1)*step/fs_ecog;

% Plot power in beta band for one channel
figure;
plot(feature_time, beta_power(:,1));
xlabel('Time (s)'); ylabel('Beta Power (Ch 1)');
title('Beta Band Power Over Time');
