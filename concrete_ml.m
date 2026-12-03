clear; 
clc;
close all;

if ~exist('figures','dir')
    mkdir('figures');
end
%% LOAD/INSPECT DATA
T = readtable('Concrete_Data.xls');

T.Properties.VariableNames = {'Cement', 'Slag', 'FlyAsh', 'Water', 'Superplasticizer', ...
    'CoarseAggregate', 'FineAggregate', 'Age', 'Strength'};

disp('First five rows:');
disp(T(1:5, :));

disp('Num of rows and columns:');
disp(size(T));

disp('Variable names:');
disp(T.Properties.VariableNames);

disp('Variable types and descriptive statistics:');
summary(T);

disp('Missing values in each column:');
disp(sum(ismissing(T)));
%% FURTHER DATA ANALYSIS

%DISTRIBUTION OF STRENGTH
figure;
histogram(T.Strength);
xlabel('Compressive Strength (MPa)');
ylabel('Number of Observations');
title('Distribution of Compressive Strength (MPa)');
grid on; 
exportgraphics(gcf,'strength_distribution.png')

% Strength vs Age
figure; 
scatter(T.Age,T.Strength,15,'filled');
xlabel('Age (days)');
ylabel('Compressive Strength (MPa)');
title('Age vs Compressive Strength');
grid on; 
exportgraphics(gcf,'strength_vs_age.png');

%Strength vs Cement
figure;
scatter(T.Cement, T.Strength, 15, 'filled');
xlabel('Cement Content (kg/m^3)');
ylabel('Compressive Strength (MPa)');
title('Cement Content versus Compressive Strength');
grid on;
exportgraphics(gcf,'strength_vs_cement.png');

%Numerical Correlations between Variables
R = corrcoef(T{:,:});
figure;
h = heatmap(T.Properties.VariableNames,T.Properties.VariableNames,R);
h.Title = 'Correlation Between Concrete Variables';
h.XLabel = 'Variable';
h.YLabel = 'Variable';
h.ColorLimits = [-1 1];

%Organizing Correlations with Strength
Correlation = R(1:8,9);
Variable = T.Properties.VariableNames(1:8)';
[~,order] = sort(abs(Correlation),'descend');
correlationTable = table(Variable(order),Correlation(order), 'VariableNames',{'Variable','CorrelationWithStrength'});
disp('Correlations With Strength');
disp(correlationTable);
exportgraphics(gcf,'strength_correlation.png');
%% PREPARE TRAINING/TEST DATA
X = T{:,1:8};
y = T.Strength;
rng(1);

% 80 TRAINING / 20 TEST
partition = cvpartition(height(T),'HoldOut',0.20);

Xtrain = X(training(partition),:);
Xtest = X(test(partition),:);

ytrain = y(training(partition),:);
ytest = y(test(partition),:);

fprintf('Training Observations Size: %d\n',length(ytrain));
fprintf('Testing Observations Size: %d\n',length(ytest));
%% TRAINING MODELS
linearModel = fitlm(Xtrain,ytrain);
treeModel = fitrtree(Xtrain,ytrain);
baggedModel = fitrensemble(Xtrain,ytrain,'Method','Bag','NumLearningCycles',100);
%% MODEL PREDICTIONS
linearPred = predict(linearModel,Xtest);
treePred = predict(treeModel,Xtest);
baggedPred = predict(baggedModel,Xtest);
%% EVALUATE PREDICTIONS
%USER DEFINED FUNCTION 
calculateMetrics = @(actual, predicted) [ ...
    mean(abs(actual(:) - predicted(:))), ...
    sqrt(mean((actual(:) - predicted(:)).^2)), ...
    1 - sum((actual(:) - predicted(:)).^2) / sum((actual(:) - mean(actual(:))).^2) ...
    ];
linearScores = calculateMetrics(ytest,linearPred);
treeScores = calculateMetrics(ytest,treePred);
baggedScores = calculateMetrics(ytest,baggedPred);

scores = [linearScores;treeScores;baggedScores];

Model = {'Linear Regression';
         'Decision Tree';
         'Bagged Tree'};
results = table(Model,scores(:,1),scores(:,2),scores(:,3), ...
    'VariableNames', ...
    {'Model','MAE','RMSE','R2'});
disp('Test-dataset model comparison:');
disp(results);

writetable(results,'model_results.csv');
%%FIND LOWEST RMSE MODEL
[~,bestIndex] = min(results.RMSE);

allPredictions = [linearPred(:),treePred(:),baggedPred(:)];

bestPred = allPredictions(:,bestIndex); 
bestName = Model{bestIndex}; 

fprintf('\nBest Model by test RMSE: %s\n',bestName); 
fprintf('MAE: %.2f MPa\n', results.MAE(bestIndex));
fprintf('RMSE: %.2f MPa\n',results.RMSE(bestIndex));
fprintf('R2: %.3f\n',results.R2(bestIndex));
%% PRED VS ACTUAL STRENGTH
figure;
scatter(ytest,bestPred,25,'filled');
hold on; 
limits = [min([ytest; bestPred]), ...
    max([ytest;bestPred])];

plot(limits,limits,'r--','LineWidth',1.5);
hold off; 

xlabel('Actual Strength (MPa)');
ylabel('Predicted Strength (MPa)');
title(['Predicted vs Actual:' bestName]);
legend('Test Predictions','Perfect Prediction', ...
    'Location', 'best');
grid on;
axis equal; 
xlim(limits);
ylim(limits);
exportgraphics(gcf,'best_prediction_comparison.png');

residuals = ytest - bestPred; 
figure; 
scatter(bestPred,residuals,25,'filled');
hold on; 
plot(limits,[0 0], 'r--', 'LineWidth',1.5);
hold off;
xlabel('Predicted Strength (MPa)');
ylabel('Residual: Actual - Predicted (MPa)');
title(['Residual Plot: ' bestName]);
grid on; 

best_percentage_over = (((size(residuals((residuals<0)))/(size(residuals)))));
fprintf('OverEstimated Indicator: %.5f\n', best_percentage_over);

%% FEATURE IMPORTANCE (BAGGED MODEL)
importance = predictorImportance(baggedModel);

[sortedImportance,order] = sort(importance,'descend');
featureNames = T.Properties.VariableNames(1:8);

figure;
bar(sortedImportance);
xticks(1:8);
xticklabels(featureNames(order));
xtickangle(45);
xlabel('Predictor');
ylabel('Importance');
title('Feature Importance: Bagged Model')
grid on; 
exportgraphics(gcf,'feature_importance_bagged.png');

Feature = featureNames(order)';
Importance = sortedImportance(:);

importanceTable = table(Feature,Importance);

disp('Bagged Tree Predictor Feature Importance')
disp(importanceTable);
writetable(importanceTable,'feature_importance.csv');











