import os

import sys
sys.path.append('')
import pandas as pd
import numpy as np
from adv_function import load_model_and_testcase, get_trace_boundary, get_layers, get_layer_bound, flatten_vec
from adv_function import nc, kmnc, tknc, snac, nbc, lsa, dsa, get_sc, idc, snpc, anpc
import argparse
import time
from tensorflow.keras.models import Model
from tqdm import tqdm


def load_flatten_trace(path, dataset_name, dataset, model_name, fitness, model, if_train=True):
    if if_train:
        trace_path = os.path.join(path, 'trace', 'train_trace', dataset_name, model_name + '_flatten.npy')
    else:
        trace_path = os.path.join(path, 'trace', 'test_trace', dataset_name, model_name + '_flatten.npy')
    if os.path.exists(trace_path):
        traces = np.load(trace_path)
    else:
        layer_names = get_layers(model)
        traces = []
        for layer_name in tqdm(layer_names):
        # for layer_name in tqdm(layer_names):
            layer = model.get_layer(layer_name)
            temp_model = Model(inputs=model.input, outputs=layer.output)
            layer_output = temp_model.predict(dataset, batch_size=1024, verbose=0)
            if layer_output[0].ndim == 3:
                # for convulutional layer where layer_output[0].ndim == 1
                layer_vector = layer_output.reshape(layer_output.shape[0], -1)
                # layer_vector = list(map(flatten_vec, layer_output))
            else:
                # layer_output[0].ndim == 1
                layer_vector = layer_output
            layer_vector = np.array(layer_vector)
            traces.append(layer_vector)
        traces = np.concatenate(traces, axis=1)
        np.save(trace_path, traces)
    return traces


def trace2fitness(fitness_type, model, train_trace, test_trace, y_train, x_test, y_test):
    if args.dataset == 'cifar100':
        num_class = 100
    else:
        num_class = 10
    if args.dataset == 'cifar100' or args.dataset == 'SVHN':
        skip = True
    else:
        skip = False

    test_sa_dir = os.path.join(args.path, 'trace', 'test_sa', fitness_type, args.dataset)
    test_sa_path = os.path.join(test_sa_dir, args.model + '.npy')
    if os.path.exists(test_sa_path):
        fitness = np.load(test_sa_path)
    else:
        train_trace = np.load(os.path.join(args.path, 'trace', 'train_trace', args.dataset, args.model + '_flatten.npy'))
        fitness = []
        layer_names = get_layers(model, skip=True)
        for layer_num in range(len(layer_names)):
            start, end = get_layer_bound(model, -1, layer_num)
            if fitness_type == 'lsa':
                sa = lsa(test_trace, y_test, train_trace, y_train, args.sa_n, True, start, end, num_classes=num_class)
            elif fitness_type == 'dsa':
                sa = dsa(test_trace, y_test, train_trace, y_train, args.sa_n, start, end)
            if sa is not None:
                fitness.append(sa)
                print("SA layer", layer_names[layer_num])
            else:
                print("None layer", layer_names[layer_num])
        fitness = np.stack(fitness)
        if not os.path.exists(test_sa_dir):
            os.makedirs(test_sa_dir)
        np.save(test_sa_path, fitness)
    return fitness


def greedy_rank(fitness):
    subset = []
    lst = list(range(fitness.shape[0]))
    CHOICE = np.random.choice(range(fitness.shape[0]))
    initial = CHOICE
    lst.remove(initial)
    subset.append(initial)
    covered_neuron, max_covered_neuron = fitness[initial], fitness[initial]
    max_coverage = np.sum(np.max(fitness, axis=0))
    while np.sum(covered_neuron) < max_coverage:
        index_covered_neuron = np.sum(fitness[lst] + covered_neuron, axis=1)
        max_covered_index = lst[np.argmax(index_covered_neuron)]
        covered_neuron = covered_neuron + fitness[max_covered_index]
        lst.remove(max_covered_index)
        subset.append(max_covered_index)
    lst_rank = np.argsort(-np.sum(fitness[lst], axis=1))
    test_rank = np.hstack((subset, np.array(lst)[lst_rank]))
    return test_rank

def greedy_rank_for_NPC(fitness):
    subset = []
    lst = list(range(fitness.shape[0]))
    CHOICE = np.random.choice(range(fitness.shape[0]))
    initial = CHOICE
    lst.remove(initial)
    subset.append(initial)
    covered_neuron = set(fitness[initial])
    max_coverage = len(set(fitness.flatten()))
    while len(covered_neuron) < max_coverage:
        index_covered_neuron = [len(set(fitness[lst][i]).union(covered_neuron)) for i in range(len(lst))]
        # index_covered_neuron = np.sum(fitness[lst] + covered_neuron, axis=1)
        max_covered_index = lst[np.argmax(index_covered_neuron)]
        covered_neuron = covered_neuron.union(set(fitness[max_covered_index]))
        lst.remove(max_covered_index)
        subset.append(max_covered_index)
        print(len(covered_neuron), max_coverage)
    test_rank = np.hstack((subset, lst))
    return test_rank


def apfd(right, sort):
    sum_all = np.sum(sort[right != 1])
    n = len(sort)
    m = np.sum(right == 0)
    return 1 - float(sum_all) / (n * m) + 1. / (2 * n)


def main():
    function_list = ['lsa', 'dsa']
    model, x_train, y_train, x_test, y_test = load_model_and_testcase(args.path, args.model, args.dataset)
    save_path = os.path.join(args.path, 'test_prioritization', args.model+'.csv')
    result = []

    right = np.argmax(model.predict(x_test), axis=1) == y_test
    for function in function_list:
        train_trace = load_flatten_trace(args.path, args.dataset, x_train, args.model, function, model, if_train=True)
        test_trace = load_flatten_trace(args.path, args.dataset, x_test, args.model, function, model, if_train=True)

        sa = trace2fitness(function, model, train_trace, test_trace, y_train, x_test, y_test)
        sa = np.nan_to_num(sa)
        test_rank = np.argsort(sa)[-1]
        test_rank = test_rank[::-1]

        sort_list = np.zeros(x_test.shape[0], dtype='int')
        sort_list[test_rank] = [i + 1 for i in range(x_test.shape[0])]
        apfd_score = apfd(right, sort_list)
        print(args.dataset, args.model, function, round(apfd_score, 2))
        result.append([function, apfd_score])
    result = pd.DataFrame(data=result, columns=['fitness', 'apfd'])
    result.to_csv(save_path, index=False)


if __name__ == '__main__':
    start_time = time.clock()
    parser = argparse.ArgumentParser()
    parser.add_argument('-dataset', default='cifar100', choices=['mnist', 'cifar10', 'cifar100', 'SVHN'], type=str)
    parser.add_argument('-model', type=str, default='vgg19', choices=['leNet_1', 'leNet_4', 'leNet_5', 'resnet20_cifar10', 'resnet50_cifar10', 'MobileNet', 'vgg13', 'vgg16', 'vgg19', 'DenseNet121', 'WRN', 'GoogleNet'])
    parser.add_argument('-path', type=str, default='')
    parser.add_argument('-batch_size', type=int, default=1024)
    parser.add_argument('-pool_type', help='pool using training or testing data_f', type=str, default='test')
    parser.add_argument('-k_kmnc', help='the parameter k for kmnc', type=int, default=10)
    parser.add_argument('-k_tknc', help='the parameter k for tknc', type=int, default=1)
    parser.add_argument('-k_nc', help='the threshold for nc', type=float, default=0.75)
    parser.add_argument('-sa_n', type=int, default=10)
    parser.add_argument('-npc_buckets', type=int, default=10)
    parser.add_argument('-idc_n', type=int, default=6)
    parser.add_argument('-idc_layer', type=str, default='all')

    args = parser.parse_args()
    print(args)
    main()
