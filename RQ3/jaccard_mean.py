# encoding=utf-8
import os
import numpy as np
import pandas as pd
from scipy import stats

# model_list = ['leNet_1', 'leNet_4', 'leNet_5', 'vgg13', 'vgg16', 'vgg19']
model_list = ['leNet_1', 'leNet_4', 'leNet_5', 'resnet20_cifar10', 'resnet50_cifar10', 'MobileNet', 'vgg13', 'vgg16', 'vgg19']
fitness_name_list = ['nc', 'tknc', 'kmnc', 'snpc', 'anpc']
fitness_param_list = ['0.75', '1', '10', '10', '10', '6']

def cal_jaccard(path, str):
    data = pd.read_csv(path)
    jaccard = data['Jaccard'].values
    if jaccard.shape[0] == 0:
        print(str, 'mem err')
        return 0, 0, 0
    else:
        mean_jaccard, std_jaccard = np.nanmean(jaccard), np.nanstd(jaccard)
        # print(str, mean_jaccard, std_jaccard)
        return mean_jaccard, std_jaccard, jaccard

# import csv

if __name__ == '__main__':
    data_dir = ''
    # model_list = ['resnet50_cifar10', 'MobileNet', 'resnet20_cifar10']
    # model_list = ['vgg19_SVHN_backup_lly']
    data = []
    for model_name in model_list:
        if model_name == 'log':
            continue
        model_data = []
        for i, fitness_name in enumerate(fitness_name_list):
            fitness_same_list = []
            fitness_diff_list = []
            fitness_p_list = []
            for iter in range(5):
                iter_dir = os.path.join(data_dir, str(iter), 'jaccard', model_name, fitness_name)
            # if model_name in ['vgg13', 'vgg16', 'vgg19'] and fitness_name != 'idc_all_layer':
            #     fitness_dir = os.path.join(model_dir, fitness_name, '10')
            # else:
            #     fitness_dir = os.path.join(model_dir, fitness_name, '3')
                same_file_path = os.path.join(iter_dir, 'same_parodam_' + fitness_param_list[i] + '.csv')
                diff_file_path = os.path.join(iter_dir, 'diff_parodam_' + fitness_param_list[i] + '.csv')
                # if not os.path.exists(same_file_path):
                #     print("skip", same_file_path)
                #     model_data.extend([0,0,0])
                #     continue
                same_mean, same_std, same_jaccard = cal_jaccard(same_file_path, 'same')
                diff_mean, diff_std, diff_jaccard = cal_jaccard(diff_file_path, 'diff')
                t, p = stats.ttest_ind(same_jaccard, diff_jaccard)
                fitness_same_list.append(same_mean)
                fitness_diff_list.append(diff_mean)
                fitness_p_list.append(p)
            fitness_same_std = np.std(fitness_same_list)
            fitness_diff_std = np.std(fitness_diff_list)
            fitness_p_std = np.std(fitness_p_list)
            print(model_name, fitness_name,fitness_same_std)
            model_data.extend([round(fitness_same_std, 3), round(fitness_diff_std, 3), round(fitness_p_std, 3)])
        data.append(model_data)
    data = np.array(data).T
    data = pd.DataFrame(data).to_csv('table2_result.csv')

