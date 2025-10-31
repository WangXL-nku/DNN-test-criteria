from tqdm import tqdm
from tensorflow.keras.models import Model
import numpy as np
import os
from keras import backend as K
import tensorflow as tf
from adv_function import *

def get_layers(model):
    layer_names = [layer.name for layer in model.layers if
                   'flatten' not in layer.name and 'input' not in layer.name]
    return layer_names


def scale_output(layer_output, rmax=1, rmin=0):
    '''given the outputs of a layer, scale the output of each sample into [0,1]'''
    for i, opt in enumerate(layer_output):
        if not opt.max() == opt.min:
            std = (opt - opt.min()) / (opt.max() - opt.min())
            layer_output[i] = std * (rmax - rmin) + rmin
        else:
            layer_output[i] -= opt.min()
    return layer_output


def cov2vec(output):
    '''convert the output of convulutional layer into a 1-D vector'''
    vector = []
    # from (28,28,4) to (4,)
    for j in range(output.shape[-1]):
        vector.append(np.mean(output[..., j]))
    vector = np.array(vector)
    return vector


def cal_samples_trace(model, dataset, fitness, model_name, batch_size=128):
    # path = os.path.join('/media/data1/DeepSuite/trace_boundary', model_name+'_train_trace.npy')
    # if os.path.exists(path):
    #     return np.load(path)
    layer_names = get_layers(model)
    traces = []
    for layer_name in tqdm(layer_names):
    # for layer_name in tqdm(layer_names):
        layer = model.get_layer(layer_name)
        temp_model = Model(inputs=model.input, outputs=layer.output)
        layer_output = temp_model.predict(dataset, batch_size=batch_size, verbose=0)
        if fitness == 'nc':
            layer_output = scale_output(layer_output)

        if layer_output[0].ndim == 3:
            # for convulutional layer where layer_output[0].ndim == 1
            layer_vector = list(map(cov2vec, layer_output))
        else:
            # layer_output[0].ndim == 1
            layer_vector = layer_output
        layer_vector = np.array(layer_vector)
        traces.append(layer_vector)
    traces = np.concatenate(traces, axis=1)
    return traces


def nc(trace, threshold):
    return trace > threshold


def kmnc(trace, k, traces_low, traces_high):
    fitness = []
    unit = (traces_high - traces_low) / float(k)
    for i in range(trace.shape[1]):
        neuron_value = trace[:, i]
        neuron_value = (neuron_value - traces_low[i]) / unit[i]
        neuron_value = np.nan_to_num(neuron_value)
        fall = np.zeros((trace.shape[0], k)).astype("bool")
        neuron_value[np.where(neuron_value < 0)] = 0
        neuron_value[np.where(neuron_value >= k)] = k - 1
        for j in range(trace.shape[0]):
            fall[j][int(neuron_value[j])] = True
        fitness.append(fall)
    fitness = np.concatenate(fitness, axis=1)
    fitness = fitness.astype("bool")
    return fitness


def nbc(trace, traces_low, traces_high):
    fitness = np.zeros((trace.shape[0], trace.shape[1] * 2))
    for i in range(trace.shape[1]):
        fitness[:, i * 2] = trace[:, i] > traces_high[i]
        fitness[:, i * 2 + 1] = trace[:, i] < traces_low[i]
    return fitness


def snac(trace, traces_high):
    fitness = np.zeros_like(trace)
    for i in range(trace.shape[1]):
        fitness[:, i] = trace[:, i] > traces_high[i]
    return fitness


def tknc(trace, t, model):
    layers = [layer for layer in model.layers if 'flatten' not in layer.name and 'input' not in layer.name]
    fitness = np.zeros_like(trace)
    check = 0
    for i in range(len(layers)):
        layer_neuron_num = int(layers[i].output.shape[-1])
        layer_split_start = check
        layer_split_end = check + layer_neuron_num
        layer_trace = trace[:, layer_split_start:layer_split_end]
        layer_trace_rank = np.argsort(-layer_trace, axis=1)
        for j in range(trace.shape[0]):
            k = min(t, layer_neuron_num)
            fitness[j][layer_split_start + layer_trace_rank[j][:k]] = 1
        check += layer_neuron_num
    return fitness


def get_param(fitness):
    if fitness == 'nc':
        return 0.75
    if fitness == 'kmnc':
        return 10
    if fitness == 'tknc':
        return 3
    if fitness == 'nbc':
        return 2
    else:
        return 1


def trace2fitness(model, trace, traces_low, traces_high, fitness_type, param=None):
    fitness = None
    if fitness_type == 'nc':
        fitness = nc(trace, param)
    elif fitness_type == 'kmnc':
        fitness = kmnc(trace, param, traces_low, traces_high)
    elif fitness_type == 'nbc':
        fitness = nbc(trace, traces_low, traces_high)
    elif fitness_type == 'snac':
        fitness = snac(trace, traces_high)
    elif fitness_type == 'tknc':
        fitness = tknc(trace, param, model)
    return fitness


def get_trace_boundary(path, model_name):
    '''get the boundary of training test cases'''
    filepath1 = os.path.join(path, 'trace_boundary', model_name + '_traces_low.npy')
    filepath2 = os.path.join(path, 'trace_boundary', model_name + '_traces_high.npy')
    traces_low = np.load(filepath1)
    traces_high = np.load(filepath2)
    return traces_low, traces_high

def cal_fitness(model, dataset, fitness, model_name):
    path = '/media/data1/DeepSuite'
    trace = cal_samples_trace(model, dataset, fitness, model_name)
    traces_low, traces_high = get_trace_boundary(path, model_name)
    traces_low = traces_low[-1*trace.shape[1]:]
    traces_high = traces_high[-1*trace.shape[1]:]
    param = get_param(fitness)
    fitness = trace2fitness(model, trace, traces_low, traces_high, fitness, param)
    return fitness, trace, traces_low, traces_high


def fitness2layer(fit_neuron, model, fitness_type):
    if fitness_type == 'kmnc':
        param = 10
    elif fitness_type == 'nbc':
        param = 2
    else:
        param = 1
    fit_neuron = int(fit_neuron/param)
    layer_names = get_layers(model)
    cot = 0
    for layer_name in layer_names:
        layer_output = model.get_layer(layer_name).output.shape[-1]
        cot += layer_output
        if cot > fit_neuron:
            return layer_name, fit_neuron - cot + layer_output



def normalize(x):
    # utility function to normalize a tensor by its L2 norm
    return x / (K.sqrt(K.mean(K.square(x))) + 1e-5)

def get_iter(model, model_name, layer_name, neuron_num, check = 1):
    # fit_neuron = fit_neuron + start
    input_tensor = model.input
    # layer_name, neuron_num = fitness2layer(fit_neuron, model, fitness)
    loss = check * K.mean(model.get_layer(layer_name).output[..., neuron_num])
    grads = K.gradients(loss, input_tensor)[0]
    if model_name in ['leNet_1', 'leNet_4', 'leNet_5']:
        grads_nm = normalize(grads)
    else:
        grads_nm = [normalize(grads[..., i]) for i in range(3)]
        grads_nm = tf.stack([grads_nm[0], grads_nm[1], grads_nm[2]], axis=3)
    iterate = K.function([input_tensor], [loss, grads_nm])
    return iterate


def get_cov_grad(x, model, fitness_type, choose_num, model_name, choosed_layer_num=2):
    if fitness_type == 'kmnc':
        param = 10
    elif fitness_type == 'nbc':
        param = 2
    else:
        param = 1

    grad = np.zeros_like(x)
    if fitness_type == 'None':
        return grad
    fitness, trace, traces_low, traces_high = cal_fitness(model, x, fitness_type, model_name)
    train_layer = get_trainable_layers(model)
    choosed_layer = train_layer
    if choosed_layer_num != -1:
        choosed_layer = choosed_layer[-choosed_layer_num:]
    start = 0
    for i, layer in enumerate(model.layers):
        if 'flatten' in layer.name or 'input' in layer.name:
            continue
        if i in choosed_layer:
            for j in range(layer.output_shape[-1] * param):
                fit_neuron = start + j
                if np.max(fitness, axis=0)[fit_neuron] == 0:
                    trace_neuron = int(fit_neuron / param)

                    if fitness_type == 'nc':
                        iterate = get_iter(model, model_name, layer.name, int(j / param))
                        choosed = np.argsort(-trace[:, trace_neuron])[:choose_num]
                        loss_value, fit_neuron_grad = iterate(x[choosed])
                        grad[choosed] += fit_neuron_grad
                    elif fitness_type == 'nbc':
                        if fit_neuron % 2 == 0:
                            choosed = np.argsort(-trace[:, trace_neuron])[:choose_num]
                            iterate = get_iter(model, model_name, layer.name, int(j / param), -1)
                        else:
                            choosed = np.argsort(trace[:, trace_neuron])[:choose_num]
                            iterate = get_iter(model, model_name, layer.name, int(j / param))
                        loss_value, fit_neuron_grad = iterate(x[choosed])
                        grad[choosed] += fit_neuron_grad

                    elif fitness_type == 'snac':
                        iterate = get_iter(model, model_name, layer.name, int(j / param))
                        choosed = np.argsort(-trace[:, trace_neuron])[:choose_num]
                        loss_value, fit_neuron_grad = iterate(x[choosed])
                        grad[choosed] += fit_neuron_grad
                    elif fitness_type == 'tknc':
                        iterate = get_iter(model, model_name, layer.name, int(j / param))
                        choosed = np.argsort(-trace[:, trace_neuron])[:choose_num]
                        loss_value, fit_neuron_grad = iterate(x[choosed])
                        grad[choosed] += fit_neuron_grad
                    elif fitness_type == 'kmnc':
                        iterate_1 = get_iter(model, model_name, layer.name, int(j / param))
                        choosed_1 = get_kmnc_choosed(trace[:, trace_neuron], traces_low[trace_neuron],
                                                     traces_high[trace_neuron], fit_neuron % 10, choose_num)
                        loss_value, fit_neuron_grad = iterate_1(x[choosed_1])
                        grad[choosed_1] += fit_neuron_grad

                        iterate_2 = get_iter(model, model_name, layer.name, int(j / param), -1)
                        choosed_2 = get_kmnc_choosed(trace[:, trace_neuron], traces_low[trace_neuron],
                                                     traces_high[trace_neuron], fit_neuron % 10, choose_num, -1)
                        loss_value, fit_neuron_grad = iterate_2(x[choosed_2])
                        grad[choosed_2] += fit_neuron_grad
        start += layer.output_shape[-1] * param
    return grad


def get_kmnc_choosed(trace, trace_low, trace_high, neuron, choose_num, check=1):
    unit = (trace_high - trace_low) / float(10)
    if check == 1:
        boundary = trace_low + unit * neuron
        c_boundary = np.where(trace < boundary)[0]
        m_choose_num = min(choose_num, c_boundary.shape[0])
        c_choosed = np.argsort(-trace[c_boundary])[:m_choose_num]
        choosed = c_boundary[c_choosed]
    else:
        boundary = trace_low + unit * (neuron+1)
        c_boundary = np.where(trace > boundary)[0]
        m_choose_num = min(choose_num, c_boundary.shape[0])
        c_choosed = np.argsort(trace[c_boundary])[:m_choose_num]
        choosed = c_boundary[c_choosed]
    return choosed