def make_test_save_name(base, sim):
    save_name = base;
    
    if sim['single_yes']:
        save_name += '_single'
    else:
        save_name += '_double'
    
    if sim['gpu_yes']:
        save_name += '_gpu'
    else:
        save_name += '_cpu'
    
    if sim['mpa_yes']:
        save_name +=  '_mpa'
    else:
        save_name += '_ss'
    
    return save_name + '.mat'
