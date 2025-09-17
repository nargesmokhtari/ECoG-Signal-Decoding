clc; clear;

base_path = 'D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\';

load(fullfile(base_path, 'ECoG.mat'));     % ECoG, ECoG_time, Fs
load(fullfile(base_path, 'Motion.mat'));   % Right_Wrist, Left_Wrist, Motion_time, Fsm

%% Pre-processing ECoG: Bandpass filter and Notch filter
fprintf('Filtering ECoG data...\n');
[b, a] = butter(4, [0.5 200] / (Fs / 2), 'bandpass');
ecog_filtered = filtfilt(b, a, ECoG);

% 60Hz filtering
d = designfilt('bandstopiir','FilterOrder',2, ...
               'HalfPowerFrequency1',59,'HalfPowerFrequency2',61, ...
               'DesignMethod','butter','SampleRate',Fs);
ecog_filtered = filtfilt(d, ecog_filtered);

%% Comparing Raw Signal and Filtered signal for 5 channel
channels_to_plot = 1:5; %num of channels
t = (0:size(ECoG, 1)-1) / Fs;  %time in second

for i = 1:length(channels_to_plot)
    ch = channels_to_plot(i);

    figure;
    plot(t, ECoG(:, ch), 'b'); hold on;        % Raw signal
    plot(t, ecog_filtered(:, ch), 'r');        % Filtered signal
    xlabel('Time (s)');
    ylabel('Amplitude');
    title(sprintf('Channel %d: Raw vs Filtered ECoG', ch));
    legend('Raw', 'Filtered');
    xlim([0 5]);  % just 5 seconds for resolution
    grid on;
end
 
% Zoomed style
figure;
t = (0:Fs*2-1) / Fs;  % First 2s

plot(t, ECoG(1:Fs*2,1), 'b'); hold on;
plot(t, ecog_filtered(1:Fs*2,1), 'r');
legend('Raw', 'Filtered');
xlabel('Time (s)');
ylabel('Amplitude');
title('Zoomed ECoG Signal (2 seconds)');

channel = 1;
segment = ECoG(1:Fs*5, channel);  % 5 ثانیه اول
segment_filt = ecog_filtered(1:Fs*5, channel);

%% Power Spectrum (PSD)
figure;
subplot(2,1,1);
pwelch(segment, [], [], [], Fs);
title('Raw Signal - Power Spectrum');

subplot(2,1,2);
pwelch(segment_filt, [], [], [], Fs);
title('Filtered Signal - Power Spectrum');
