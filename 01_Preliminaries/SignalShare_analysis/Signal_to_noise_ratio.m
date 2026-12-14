%% Signal-share diagnostic for the forecasting study period
% Target for horizon k:
%   Y_i,t(k) = delta_w_i,t+1 + ... + delta_w_i,t+k
%
% The main comparison uses every feasible daytime origin for each horizon.
% A balanced robustness comparison additionally holds origins and rows fixed
% across horizons. Both versions estimate the hive-hour signal leave-one-out.

clear; clc; close all;

% % Settings

HERE        =  fileparts(mfilename('fullpath'));
INPUT_FILE  =  fullfile(fileparts(HERE), 'hourly_dataframe_new.csv');
OUTPUT_DIR  =  HERE;

KS            =  1:6;
ACTIVE_START  =  9;
ACTIVE_END    =  19;
COMMON_END    =  ACTIVE_END - max(KS);
SAMPLE_START  =  datetime(2022, 4, 1);
SAMPLE_END    =  datetime(2022, 7, 10);
SELECTED_K    =  4;

if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end

%% Read the cleaned hourly hive panel

T           =  readtable(INPUT_FILE, 'TextType', 'string');
T.hive_id   =  string(T.hive_id);
T.delta_w   =  double(T.delta_w);

if ~isdatetime(T.ts_hour)
    T.ts_hour = datetime(T.ts_hour, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
end

T.date = dateshift(T.ts_hour, 'start', 'day');
T = T(T.date >= SAMPLE_START & T.date <= SAMPLE_END, :);
T = sortrows(T, {'hive_id', 'ts_hour'});

fprintf('Diagnostic sample: %s to %s\n', string(SAMPLE_START), string(SAMPLE_END));
fprintf('Rows: %d | hives: %d\n', height(T), numel(unique(T.hive_id)));

%% Construct the future hourly changes for all candidate horizons

future_delta = nan(height(T), max(KS));
hives = unique(T.hive_id);

for h = 1:numel(hives)
    rows = find(T.hive_id == hives(h));
    x = T.delta_w(rows);
    time = T.ts_hour(rows);

    for j = 1:max(KS)
        future_x = [x(j+1:end); nan(j, 1)];
        future_time = [time(j+1:end); NaT(j, 1)];
        valid = future_time == time + hours(j);
        future_delta(rows, j) = future_x;
        future_delta(rows(~valid), j) = nan;
    end
end

%% Main analysis: every feasible origin for each horizon

main_results = table();

for k = KS
    complete_target = all(~isnan(future_delta(:, 1:k)), 2);
    latest_origin = ACTIVE_END - k;
    rows = T.hour >= ACTIVE_START & T.hour <= latest_origin ...
        & complete_target;
    target = sum(future_delta(:, 1:k), 2);

    [n, signal_share, signal_var] = leave_one_out_signal( ...
        target(rows), T.hive_id(rows), T.hour(rows));

    new_row = table(k, n, ACTIVE_START, latest_origin, ...
        signal_share, signal_var, ...
        'VariableNames', {'k', 'N', 'OriginStartHour', 'OriginEndHour', ...
        'SignalShare', 'SignalVar'});
    main_results = [main_results; new_row]; %#ok<AGROW>
end

fprintf('\nSignal-share comparison: all feasible origins for each k\n');
disp(main_results);

%% Robustness analysis: common origins and observations for every horizon

complete_max_horizon = all(~isnan(future_delta(:, 1:max(KS))), 2);
balanced_rows = T.hour >= ACTIVE_START & T.hour <= COMMON_END ...
    & complete_max_horizon;
balanced = table();

for k = KS
    target = sum(future_delta(:, 1:k), 2);

    [n, signal_share, signal_var] = leave_one_out_signal( ...
        target(balanced_rows), T.hive_id(balanced_rows), ...
        T.hour(balanced_rows));

    new_row = table(k, n, ACTIVE_START, COMMON_END, ...
        signal_share, signal_var, ...
        'VariableNames', {'k', 'N', 'OriginStartHour', 'OriginEndHour', ...
        'SignalShare', 'SignalVar'});
    balanced = [balanced; new_row]; %#ok<AGROW>
end

fprintf('\nBalanced robustness: common origins %02d:00 to %02d:00\n', ...
    ACTIVE_START, COMMON_END);
disp(balanced);

%% Save tables and figures

writetable(main_results, fullfile(OUTPUT_DIR, ...
    'signal_share_signal_var_by_horizon.csv'));
writetable(balanced, fullfile(OUTPUT_DIR, ...
    'signal_share_signal_var_by_horizon_balanced.csv'));

plot_diagnostic(main_results, SELECTED_K, ...
    fullfile(HERE, 'Signal_to_noise_ratio.eps'));

selected = main_results(main_results.k == SELECTED_K, :);
[best_share, best_index] = max(main_results.SignalShare);
best_k = main_results.k(best_index);

fprintf('\nMaximum: k = %d (%.2f%%)\n', best_k, 100 * best_share);
fprintf('Forecast design: k = %d (%.2f%%)\n', ...
    SELECTED_K, 100 * selected.SignalShare);
fprintf('Saved outputs in: %s\n', OUTPUT_DIR);

%% Local functions

function [n, signal_share, signal_var] = leave_one_out_signal(y, hive, hour)
    group = findgroups(hive, hour);
    group_sum = splitapply(@sum, y, group);
    group_count = splitapply(@numel, y, group);

    eligible = group_count(group) > 1;
    y = y(eligible);
    group = group(eligible);
    signal = (group_sum(group) - y) ./ (group_count(group) - 1);

    n = numel(y);
    signal_var = var(signal);
    signal_share = signal_var / var(y);
end


function plot_diagnostic(results, selected_k, eps_file)
    figure('Color', 'w', 'Position', [100 100 900 500]);
    hold on;

    dark_blue = [31 78 121] / 255;

    plot(results.k, 100 * results.SignalShare, '-o', ...
        'Color', dark_blue, 'LineWidth', 2.2, ...
        'MarkerSize', 7, 'MarkerFaceColor', dark_blue);

    selected_row = results.k == selected_k;
    selected_share = 100 * results.SignalShare(selected_row);
    plot(selected_k, selected_share, 'o', ...
        'Color', dark_blue, 'MarkerFaceColor', 'w', ...
        'MarkerSize', 11, 'LineWidth', 1.8);
    text(selected_k + 0.12, selected_share + 0.6, ...
        sprintf('Selected k = %d', selected_k), ...
        'Color', dark_blue, 'FontSize', 14);

    shares = 100 * results.SignalShare;
    ylim([floor(min(shares) - 2), ceil(max(shares) + 2)]);
    xlim([min(results.k) - 0.2, max(results.k) + 0.2]);
    xticks(results.k);
    set(gca, 'FontSize', 14, 'LineWidth', 1.0);
    xlabel('Aggregation horizon k (hours)', 'FontSize', 16);
    ylabel('Signal share (%)', 'FontSize', 16);
    grid on;
    box on;

    exportgraphics(gcf, eps_file, 'ContentType', 'vector');
    close(gcf);
end
