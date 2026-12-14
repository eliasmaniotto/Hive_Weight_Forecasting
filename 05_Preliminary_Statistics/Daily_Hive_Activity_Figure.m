%% Daily hive activity and seven-day moving average

clear; clc; close all;

HERE       = fileparts(mfilename('fullpath'));
ROOT       = fileparts(HERE);
INPUT_FILE = fullfile(ROOT, '01_Preliminaries', 'hourly_dataframe_new.csv');
OUTPUT_DIR = fullfile(HERE, 'outputs');

if ~exist(OUTPUT_DIR, 'dir')
    mkdir(OUTPUT_DIR);
end

%% Read the cleaned hourly panel

T = readtable(INPUT_FILE, 'TextType', 'string');

if ~isdatetime(T.ts_hour)
    T.ts_hour = datetime(T.ts_hour, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
end
if ~isnumeric(T.hour)
    T.hour = str2double(string(T.hour));
end
if ~isnumeric(T.delta_w)
    T.delta_w = str2double(string(T.delta_w));
end

% Keep the daytime hours relevant to forecast origins and targets.
T = T(T.hour >= 9 & T.hour <= 19 & ~isnan(T.delta_w), :);
T.date = dateshift(T.ts_hour, 'start', 'day');

%% Daily mean absolute change and trailing seven-day average

[group, dates] = findgroups(T.date);
daily_mean = splitapply(@(x) mean(abs(x), 'omitnan'), T.delta_w, group);

D = sortrows(table(dates, daily_mean), 'dates');
D.moving_average_7d = movmean( ...
    D.daily_mean, [6 0], 'omitnan', 'Endpoints', 'shrink');

%% Figure

% Match the manuscript width so the exported text does not need shrinking.
figure_width = 290 / 72.27;  % LaTeX points converted to inches
figure_height = 2.6;
fig = figure('Color', 'w', 'Units', 'inches', ...
    'Position', [1 1 figure_width figure_height]);
ax = axes(fig, 'Position', [0.20 0.20 0.77 0.75], ...
    'FontName', 'Times New Roman', 'FontSize', 10, ...
    'LineWidth', 0.7, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
hold(ax, 'on');

dark_blue = [31 78 121] / 255;
light_blue = [159 182 200] / 255;

h1 = plot(ax, D.dates, D.daily_mean, ...
    'Color', light_blue, 'LineWidth', 0.7);
h2 = plot(ax, D.dates, D.moving_average_7d, ...
    'Color', dark_blue, 'LineWidth', 1.3);

% Mark the last day of the test period without shading the plot.
xline(ax, datetime(2022, 7, 10), '--', ...
    'Color', [0.45 0.45 0.45], 'LineWidth', 0.8, ...
    'HandleVisibility', 'off');

xlim(ax, [datetime(2022, 4, 1), datetime(2022, 8, 31)]);
xticks(ax, datetime(2022, 4:8, 1));
xtickformat(ax, 'MMM');
ax.XAxis.SecondaryLabel.Visible = 'off';  % The caption already gives the year.
xlabel(ax, 'Date', 'FontName', 'Times New Roman', 'FontSize', 10);
ylabel(ax, {'Mean absolute hourly', 'weight change (kg)'}, ...
    'FontName', 'Times New Roman', 'FontSize', 10);
grid(ax, 'on');
ax.XGrid = 'off';
ax.GridColor = [0.80 0.80 0.80];
ax.GridAlpha = 1;
box(ax, 'on');
axtoolbar(ax, {});
drawnow;

% PDF includes embeddable fonts. Keep the EPS for existing manuscript links.
% Explicit dimensions and figure padding preserve the intended printed size.
basename = 'figure_01_daytime_hive_weight_activity_matlab_large';
for extension = ["pdf", "eps"]
    exportgraphics(fig, fullfile(OUTPUT_DIR, basename + "." + extension), ...
        'ContentType', 'vector', 'BackgroundColor', 'white', ...
        'Units', 'inches', 'Width', figure_width, 'Height', figure_height, ...
        'Padding', 'figure');
end

fprintf('Saved daily activity figure in: %s\n', OUTPUT_DIR);
