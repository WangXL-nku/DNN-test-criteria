# encoding=utf-8
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
# import tensorflow as tf
# physical_devices = tf.config.experimental.list_physical_devices('GPU')
# assert len(physical_devices) > 0, "Not enough GPU hardware devices available"
# config = tf.config.experimental.set_memory_growth(physical_devices[0], True)
# tf.compat.v1.disable_eager_execution()
import sys

sys.path.append('/home/zhiyu/DeepSuite/adversarial/')
from adv_function import *
import csv
import argparse
from keras.utils import to_categorical


num_div_list = [i for i in range(1, 11)]
each_div_list = [800//num_div_list[i] for i in range(10)]


def init(fitness_type):
    if fitness_type == 'nc':
        trace_path = os.path.join(args.path, 'trace', 'test_trace', args.dataset, args.model + '_nc.npy')
    else:
        trace_path = os.path.join(args.path, 'trace', 'test_trace', args.dataset, args.model + '.npy')
    trace = np.load(trace_path)

    fitness_cot = 1
    if fitness_type == 'nc':
        param = [args.k_nc]
    elif fitness_type == 'tknc' or fitness_type == 'tknp':
        param = [args.k_tknc]
        fitness_cot = args.k_tknc
    elif fitness_type == 'kmnc':
        param = [args.k_kmnc]
        fitness_cot = args.k_kmnc
    elif fitness_type == 'idc':
        param = [args.idc_n]
    elif fitness_type == 'lsa' or fitness_type == 'dsa':
        # param = ['10', '50', '100', '200', '500', '1000']
        param = [args.sa_n]
    else:
        if fitness_type == 'nbc':
            fitness_cot = 2
        param = ['NONE']
    return trace, param


def trace2fitness(fitness_type, model, trace, traces_low, traces_high, x_train, y_train, x_test, y_test):
    if args.dataset == 'cifar100' or args.dataset == 'SVHN':
        skip = True
    else:
        skip = False
    if args.dataset == 'cifar100':
        num_class = 100
    else:
        num_class = 10
    if fitness_type == 'nc':
        fitness = nc(trace, args.k_nc)
    elif fitness_type == 'snpc':
        fitness = snpc(args.path, args.dataset, args.model, args.npc_buckets)
    elif fitness_type == 'anpc':
        fitness = anpc(args.path, args.dataset, args.model, args.npc_buckets)
    elif fitness_type == 'kmnc':
        fitness = kmnc(trace, args.k_kmnc, traces_low, traces_high)
    elif fitness_type == 'nbc':
        fitness = nbc(trace, traces_low, traces_high)
    elif fitness_type == 'snac':
        fitness = snac(trace, traces_high)
    elif fitness_type == 'tknc':
        fitness = tknc(trace, args.k_tknc, model, skip)
    elif fitness_type == 'idc':
        if args.dataset != 'mnist':
            only_last_layer = True
        else:
            only_last_layer = False
        fitness = idc(model, args.dataset, args.model, x_train, y_train, x_test, y_test, args.idc_n, args.idc_layer,
                      only_last_layer=only_last_layer)
    else:
        test_sa_dir = os.path.join(args.path, 'trace', 'test_sa', fitness_type, args.dataset)
        test_sa_path = os.path.join(test_sa_dir, args.model + '.npy')
        if os.path.exists(test_sa_path):
            fitness = np.load(test_sa_path)
        else:
            train_trace = np.load(os.path.join(args.path, 'trace', 'train_trace', args.dataset, args.model + '.npy'))
            fitness = []
            layer_names = get_layers(model, skip=True)
            for layer_num in range(len(layer_names)):
                start, end = get_layer_bound(model, -1, layer_num)
                if fitness_type == 'lsa':
                    sa = lsa(trace, y_test, train_trace, y_train, args.sa_n, True, start, end, num_classes=num_class)
                elif fitness_type == 'dsa':
                    sa = dsa(trace, y_test, train_trace, y_train, args.sa_n, start, end)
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

def main():
    fitness_list = ['snpc', 'anpc']
    # fitness_list = ['idc', 'dsa', 'lsa', 'nc', 'nbc', 'kmnc', 'tknc', 'snac']
    # fitness_list = ['idc']
    # fitness_list = ['nbc', 'nc', 'kmnc', 'tknc', 'snac']

    model, x_train, y_train, x_test, y_test = load_model_and_testcase(args.path, args.model, args.dataset)
    traces_low, traces_high = get_trace_boundary(args.path, args.dataset, args.model)
    save_dir = os.path.join(args.path, 'RQ1', 'diversity', args.dataset, args.model)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for fitness_type in fitness_list:
        trace, params = init(fitness_type)
        save_path = os.path.join(save_dir, fitness_type + '.csv')
        if not os.path.exists(save_path):
            with open(save_path, 'w') as f:
                writer = csv.writer(f)
                writer.writerow(['fitness', 'num_div', 'each_div', 'coverage'])

        for div_id, num_div in enumerate(num_div_list):
            each_div = each_div_list[div_id]
            print(fitness_type, num_div, each_div)
            D = {}
            for i in range(0, len(y_test)):
                if y_test[i] not in D.keys():
                    D[y_test[i]] = [i]
                else:
                    D[y_test[i]].append(i)
            # print('div: ', D.keys())

            # for d in D.keys():
            #     print('key: ', d, ' D[d]: ', len(D[d]))
            test_fitness = trace2fitness(fitness_type, model, trace, traces_low, traces_high, x_train, y_train, x_test, y_test)
            # m_fitness = np.nan_to_num(test_fitness)
            m_fitness = test_fitness
            # m_fitness = np.delete(test_fitness, np.isnan(np.sum(test_fitness, axis=1)), axis=0)
            # m_fitness = np.delete(m_fitness, np.isinf(np.sum(m_fitness, axis=1)), axis=0)
            # test_fitness = trace2fitness(model, test_trace, traces_low, traces_high, fitness_type, x_train, y_train, x_test, y_test, train_trace=train_trace)

            if fitness_type == 'lsa' or fitness_type == 'dsa':
                fitness_set = []
                for i in range(m_fitness.shape[0]):
                    cov = get_sc(
                        np.amin(m_fitness[i]), m_fitness[i][np.argsort(-m_fitness[i])[5]], int(args.sa_n), m_fitness[i]
                    )
                    cov[np.where(cov > int(args.sa_n) - 1)] = int(args.sa_n) - 1
                    layer_fitness = to_categorical(cov)
                    fitness_set.append(layer_fitness)
                test_fitness = np.concatenate(fitness_set, axis=1)

            for j in range(args.iterations):
                div_idx = random.sample(D.keys(), num_div)
                # print('div_idx: ', div_idx)
                selected_idx = []
                for d in div_idx:
                    selected_idx.extend(random.sample(D[d], each_div))

                # print('test_fitness.shape: ', test_fitness.shape)
                selected_fitness = test_fitness[selected_idx, :]

                # print('type of selected fitness: ', type(selected_fitness))
                # print('size of selected fitness: ', selected_fitness.shape)
                if fitness_type in ['snpc', 'anpc']:
                    coverage = len(set(selected_fitness.flatten()))
                else:
                    coverage = np.max(selected_fitness, axis=0)
                    coverage_rate = np.sum(coverage) / coverage.shape[0]

                with open(save_path, 'a') as f:
                    writer = csv.writer(f)
                    writer.writerow([fitness_type, num_div, each_div, coverage])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-dataset', help='dataset is either mnist or cifar10', type=str,
                        default='cifar10')
    parser.add_argument('-model', help='model of mnist is leNet_1/leNet_4/leNet_5/resnet20/vgg16', type=str,
                        default='MobileNet')
    parser.add_argument('-ood_dataset', type=str, default='SUN')
    parser.add_argument('-path', help='directory where models and datasets are stored', type=str,
                        default='/media/data2/wzy/DeepSuite/')
    parser.add_argument('-save_path', type=str, default='/media/data2/wzy/DeepSuite/')
    parser.add_argument('-batch_size', type=int, default=1024)
    parser.add_argument('-pool_type', help='pool using training or testing data_f', type=str, default='test')
    parser.add_argument('-k_kmnc', help='the parameter k for kmnc', type=int, default=10)
    parser.add_argument('-k_tknc', help='the parameter k for tknc', type=int, default=1)
    parser.add_argument('-k_nc', help='the threshold for nc', type=float, default=0.75)
    parser.add_argument('-sa_layer', help='layer_num for sa, 0:1st layer; 1:inner layer ; 2:last layer; -1:all layer',
                        type=int, default=-1)
    parser.add_argument('-sa_n', type=int, default=10)
    parser.add_argument('-idc_n', type=int, default=6)
    parser.add_argument('-npc_buckets', type=int, default=10)
    parser.add_argument('-idc_layer', type=str, default='all')
    parser.add_argument('-pool_iter', type=int, default=1000)
    parser.add_argument('-wrong_rate', type=float, default=0.1)
    parser.add_argument('-it', '--iterations', help='the number of interations', type=int, default=30)

    args = parser.parse_args()
    print(args)
    main()
