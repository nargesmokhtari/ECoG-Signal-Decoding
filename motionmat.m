% Load Motion.mat file and inspect its structure
clc;
clear;

% Load motion data
motion_file = 'D:\فایل های mc-1\data\mc-1\Bilateral\2018-07-12_(S1)\Motion.mat';
load(motion_file);   % Should load variables: Right_Wrist, Left_Wrist, Motion_time, Fsm

wrist = Right_Wrist;

time = Motion_time;
Fs_motion = Fsm;

% Plot the 3D trajectory of the wrist
figure;
plot3(wrist(:,1), wrist(:,2), wrist(:,3), 'LineWidth', 1.5);
xlabel('X (forward-backward)');
ylabel('Y (left-right)');
zlabel('Z (up-down)');
title('3D Wrist Trajectory');
grid on;
axis equal;

% Compute velocity to estimate movement states
velocity = [0; sqrt(sum(diff(wrist).^2, 2)) * Fs_motion];
thresh = mean(velocity) + std(velocity); 
state = zeros(size(velocity));
state(velocity > thresh) = 1;  % 1 = movement, 0 = idle

% Plot velocity and state
time_vec = (0:length(state)-1) / Fs_motion;
figure;
subplot(2,1,1);
plot(time_vec, velocity);
title('Wrist Velocity'); ylabel('Speed'); xlabel('Time (s)');

subplot(2,1,2);
plot(time_vec, state);
title('Movement State (0 = Idle, 1 = Movement)'); ylabel('State'); xlabel('Time (s)');
