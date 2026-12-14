%% Signal-share robustness on the union of the three training periods
% Same target, hours and leave-one-out signal as Signal_to_noise_ratio.m.
% Use the cleaned hourly panel within the pooled training dates, not the
% complete-case model input files. No models are estimated here.
% Count overlapping hive-hours once, without stacking the three samples.
% The union is 1 April-12 June: Early test dates are included because they
% belong to Late training. This is not an all-test-excluded diagnostic.
% Original paper files are unchanged; CSVs go to robustness_training.

clear; clc;

%% Settings: dates match 06_Models/model_config.py

HERE = fileparts(mfilename('fullpath'));
INPUT_FILE = fullfile(fileparts(HERE), 'hourly_dataframe_new.csv');
OUTPUT_DIR = fullfile(HERE, 'robustness_training');

TRAIN_START = datetime(["2022-04-01"; "2022-04-15"; "2022-04-29"], ...
    'InputFormat', 'yyyy-MM-dd', 'Format', 'yyyy-MM-dd');
TRAIN_END = datetime(["2022-05-15"; "2022-05-29"; "2022-06-12"], ...
    'InputFormat', 'yyyy-MM-dd', 'Format', 'yyyy-MM-dd');
KS = 1:6;
ACTIVE_START = 9;
ACTIVE_END = 19;
SELECTED_K = 4;

%% Read once; keep the union before constructing any future targets

T = readtable(INPUT_FILE, 'TextType', 'string');
T.hive_id = string(T.hive_id);
T.delta_w = double(T.delta_w);
if ~isdatetime(T.ts_hour)
    T.ts_hour = datetime(T.ts_hour, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
end
T.date = dateshift(T.ts_hour, 'start', 'day');
T = sortrows(T, {'hive_id', 'ts_hour'});
assert(all(T.hour == hour(T.ts_hour)), 'Hour and timestamp disagree.');
assert(height(unique(T(:, {'hive_id', 'ts_hour'}))) == height(T), ...
    'Duplicate hive-hour observations.');

training_rows = false(height(T), 1);
for w = 1:numel(TRAIN_START)
    training_rows = training_rows | ...
        (T.date >= TRAIN_START(w) & T.date <= TRAIN_END(w));
end
period = T(training_rows, :);
assert(~isempty(period), 'No observations in the pooled training sample.');
sample_start = min(TRAIN_START);
sample_end = max(TRAIN_END);
future_delta = nan(height(period), max(KS));
hives = unique(period.hive_id);

% Exact timestamp checks prevent targets from spanning missing hours.
% Restricting the panel first prevents targets from leaving the date union.
for h = 1:numel(hives)
    rows = find(period.hive_id == hives(h));
    x = period.delta_w(rows);
    time = period.ts_hour(rows);
    for j = 1:max(KS)
        if numel(rows) <= j
            continue;
        end
        origins = (1:numel(rows)-j)';
        valid = time(origins + j) == time(origins) + hours(j);
        future_delta(rows(origins(valid)), j) = x(origins(valid) + j);
    end
end

%% Compare horizons on this one pooled sample

main = compare_horizons(period, future_delta, KS, ACTIVE_START, ACTIVE_END, false);
balanced = compare_horizons(period, future_delta, KS, ACTIVE_START, ACTIVE_END, true);
assert(all(balanced.N == balanced.N(1)), 'Balanced sample sizes differ.');
prefix = table(repmat("Pooled", numel(KS), 1), ...
    repmat(sample_start, numel(KS), 1), repmat(sample_end, numel(KS), 1), ...
    'VariableNames', {'Window', 'TrainStart', 'TrainEnd'});
main_results = [prefix, main];
balanced_results = [prefix, balanced];

[main_best_share, main_index] = max(main.SignalShare);
[balanced_best_share, balanced_index] = max(balanced.SignalShare);
main_k4 = main.SignalShare(main.k == SELECTED_K);
balanced_k4 = balanced.SignalShare(balanced.k == SELECTED_K);
summary = table("Pooled", sample_start, sample_end, numel(hives), ...
    main.k(main_index), main_best_share, main_k4, main_k4 == main_best_share, ...
    balanced.k(balanced_index), balanced_best_share, balanced_k4, ...
    balanced_k4 == balanced_best_share, ...
    'VariableNames', {'Window', 'TrainStart', 'TrainEnd', 'HivesInPeriod', ...
    'MainBestK', 'MainBestShare', 'MainK4Share', 'MainK4IsMaximum', ...
    'BalancedBestK', 'BalancedBestShare', 'BalancedK4Share', 'BalancedK4IsMaximum'});

fprintf('\nPooled training: %s to %s | %d hives | %d unique hive-hours\n', ...
    string(sample_start), string(sample_end), numel(hives), height(period));
fprintf('Overlapping training observations are counted only once.\n');
fprintf('The union includes Early test dates used in Late training.\n');
fprintf('\nMain comparison: origins 09:00 to 19:00 minus k\n');
disp(main);
fprintf('Balanced comparison: the same 09:00-13:00 observations for all k\n');
disp(balanced);
fprintf('Main maximum: k=%d (%.4f%%); k=4: %.4f%%\n', ...
    main.k(main_index), 100 * main_best_share, 100 * main_k4);
fprintf('Balanced maximum: k=%d (%.4f%%); k=4: %.4f%%\n', ...
    balanced.k(balanced_index), 100 * balanced_best_share, 100 * balanced_k4);

%% Save pooled results; signal shares are fractions, as in the original CSVs

if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end
writetable(main_results, fullfile(OUTPUT_DIR, 'signal_share_by_training_period.csv'));
writetable(balanced_results, fullfile(OUTPUT_DIR, 'signal_share_by_training_period_balanced.csv'));
writetable(summary, fullfile(OUTPUT_DIR, 'signal_share_training_summary.csv'));
fprintf('\nSummary of the pooled training calculation\n');
disp(summary);
fprintf('Saved outputs in: %s\n', OUTPUT_DIR);

%% Local functions

function results = compare_horizons(T, future_delta, ks, first_hour, last_hour, balanced)
    results = table();
    common_rows = T.hour >= first_hour & T.hour <= last_hour - max(ks) ...
        & all(~isnan(future_delta), 2);
    for k = ks
        latest_origin = last_hour - k;
        rows = T.hour >= first_hour & T.hour <= latest_origin ...
            & all(~isnan(future_delta(:, 1:k)), 2);
        if balanced
            latest_origin = last_hour - max(ks);
            rows = common_rows;
        end
        target = sum(future_delta(:, 1:k), 2);
        [n, signal_share, signal_var] = leave_one_out_signal( ...
            target(rows), T.hive_id(rows), T.hour(rows));
        row = table(k, n, first_hour, latest_origin, signal_share, signal_var, ...
            'VariableNames', {'k', 'N', 'OriginStartHour', 'OriginEndHour', ...
            'SignalShare', 'SignalVar'});
        results = [results; row]; %#ok<AGROW>
    end
end

function [n, signal_share, signal_var] = leave_one_out_signal(y, hive, hour)
    group = findgroups(hive, hour);
    group_sum = splitapply(@sum, y, group);
    group_count = splitapply(@numel, y, group);
    eligible = group_count(group) > 1;
    y = y(eligible);
    group = group(eligible);
    signal = (group_sum(group) - y) ./ (group_count(group) - 1);
    n = numel(y);
    assert(n > 1 && var(y) > 0, 'Insufficient observations or zero target variance.');
    signal_var = var(signal);
    signal_share = signal_var / var(y);
end
