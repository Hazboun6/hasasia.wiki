A more efficient method for performing matrix multiplication via Disk has been found using `dask.array`. **Dask Arrays** utilize chunking to break up large matrices into smaller pieces of data. This is beneficial because it allows control on how much of the original array can be placed into memory. **Dask Arrays** can perform mostly the same operations as `numpy.array`, with some limitations, specially that there is not a `numpy.linalg` library for them. Lastly, if you want the full **Dask Array** placed into memory, you must use `dask.array.compute()`, which runs the computation and results in the standard `numpy.array`. 

The useful operation for **Dask Arrays** was `dask.array.matmult` and `dask.array.to_hdf5`. In this code, I am able to create a matrix multiplication operation, and compute the operation in chunks, and upload the result into an **hdf5** file. The incremental matrix multiplication was the solution that I have been looking for in past implementations. Not only was this a viable option, but the speed at which it computes is comparable to `numpy.matmul` on RAM. This was very surprising, but the speed comes from the fact that those chunks of data being used in the matrix multiplication is utilizing memory. In previous attempts, I was only reading a single row and a single column and performing the matrix multiplication via a for-loop. `dask.array.matmult` uses `numpy.matmul`.

One noticeable conflict in the future utilizing this method is the lack of `numpy.linalg` compatibility, specifically the lack of an equivalent `numpy.linalg.inv`. While there is a `dask.array.inv`, it utilizing **LU decomposition** in order to calculate the inverse, which provides limited usage. 

In conclusion, attached is the python script and results used to compare the speeds of matrix multiplication with `numpy`, `jax.numpy` and `dask.array`. It actually uses two scripts. The first runs the matrix multiplication computation, and the other grabs the profile data and plots it:

**Computational Script:** 

```
import numpy as np
import jax.numpy as jnp
import dask.array as da
import h5py, os, time
import matplotlib.pyplot as plt

if __name__ == '__main__':
    path = r'/home/gourliek/Desktop/Mat_Mult_Data'
    os.mkdir(path)
    lower = 1
    upper = 10000
    null_time = time.time()

    with open(path+'/dim_time_data.txt', 'w') as file:
        with h5py.File(path+'/test.hdf5', 'a') as hdf5_file:
            while lower <= upper:
                N = lower
                if N > 1000:
                    chunk = 1000
                else:
                    chunk = N

                m_1 = np.random.rand(N,N)
                m_2 = np.random.rand(N,N)

                time_start = time.time()
                C_1 = np.matmul(m_1, m_2)
                time_end = time.time()
                numpy_t = time_end - time_start
                del C_1

                time_start = time.time()
                C_2 = jnp.matmul(m_1, m_2)
                time_end = time.time()
                jax_t = time_end - time_start
                del C_2

                m_1_da = da.from_array(m_1,chunks=(chunk,chunk))
                m_2_da = da.from_array(m_2,chunks=(chunk,chunk))
                product_da = da.matmul(m_1_da,m_2_da)
                time_start = time.time()
                
                da.to_hdf5(hdf5_file.filename, {'product_'+str(N) : product_da}, chunks=(chunk,chunk))
                product_p = hdf5_file['product_'+str(N)]
                product_dask_hdf5 = product_p[...]
                time_end = time.time()
                disk_t = time_end - time_start
                del product_dask_hdf5, hdf5_file['product_'+str(N)]
                hdf5_file.flush()

                file.write(f'{numpy_t}\t{jax_t}\t{disk_t}\t{N}\n')
                lower = lower + 1
                print(f'\r{round(N/upper * 100,4)} % complete',end='',flush=True)
        finish_time = time.time()
        print(f'Total Time: {finish_time-null_time}')

    with h5py.File('/home/gourliek/Desktop/Mat_Mult_Data/test.hdf5', 'r') as hdf5_file:
        print("Keys in HDF5 file:", list(hdf5_file.keys()))
```

**Plotter Script:**
```
import os, subprocess
import matplotlib.pyplot as plt

def save_data():
    dat_list = []
    command_1 = ["mprof", "run", "disk_mem_matrix_mult.py"]
    command_2 = ['mprof', 'list']
    command_3 = ["mprof", "clean"]

    os.chdir(r'/home/gourliek/Desktop/')
    subprocess.run(command_1, check = True)
    subprocess.run(command_2, check = True)
    mprof_list_path = subprocess.check_output(command_2, text=True)

    mprof_list = mprof_list_path.split('\n')
    del mprof_list[-1]

    for file in mprof_list:
        new_file=file.split()
        dat_list.append(new_file[1])

    for dat in dat_list:
        dat_file = os.path.join(r'/home/gourliek/Desktop/',dat)
        mem = []
        times = []
        with open(dat_file, 'r') as file:
            text = file.read()
            text = text.split('\n')
            del text[0]
            del text[-1]
            for words in text:
                raw_data = words.split(' ')
                del raw_data[0]
                mem.append(float(raw_data[0]))
                times.append(float(raw_data[1]))

        min_time = times[0]
        new_times = [Time - min_time for Time in times]
        del times
        with open(directory + '/time_mem_data.txt', 'w') as file:
            for i in range(len(mem)):
                file.write(f"{new_times[i]} {mem[i]}\n")

    subprocess.run(command_3, check = True)


if __name__ == '__main__':
    directory  = r'/home/gourliek/Desktop/Mat_Mult_Data'
    time_data = []
    mem_data = []
    numpy = []
    jax = []
    disk = []
    dim = []

    #if data is already saved to folder, comment save_data() out and it will just analyze the data
    save_data()

    with open(directory  + '/time_mem_data.txt', 'r') as file:
        for line in file:
            line = line.strip('\n')
            line = line.split()
            time_data.append(float(line[0]))
            mem_data.append(float(line[1]))

    with open(directory  + '/dim_time_data.txt', 'r') as file:
        for line in file:
            line = line.strip('\n')
            line = line.split()
            numpy.append(float(line[0]))
            jax.append(float(line[1]))
            disk.append(float(line[2]))
            dim.append(float(line[3]))

   
    plt.plot(time_data,mem_data, c = 'black')
    plt.title(f"Memory vs Time")
    plt.xlabel('time [s]')
    plt.ylabel('RAM memory usage [MB]')
    plt.grid()
    plt.axhline(y=0, color = 'black')
    plt.axvline(x = 0, color = 'black')
    plt.savefig(directory+'/mem_time.png') 
    plt.show()


    plt.plot(dim, numpy, c = 'red',label = 'Numpy')
    plt.plot(dim, jax, c = 'black',label = 'Jax')
    plt.plot(dim, disk, c = 'blue', label = 'Disk with Dask')
    plt.title(f'Matrix Multiplcation')
    plt.xlabel('Dimension [N]')
    plt.ylabel('Time [s]')
    plt.grid()
    plt.legend()
    plt.savefig(directory+'/mat_mult_time.png') 
    plt.show()
```

**Results:**
![mem_time](https://github.com/Hazboun6/hasasia/assets/139923929/f681ec8f-764c-4edb-af61-2fc00d304f58)

![mat_mult_time](https://github.com/Hazboun6/hasasia/assets/139923929/84f74f76-86b5-4b98-9767-778c87fa8cc2)

*This last plot got the furthest dimension before PC crashed. This crash is why there is not a Memory vs Time attached to it:*
![mat_mult_time](https://github.com/Hazboun6/hasasia/assets/139923929/41d54c15-c407-4e6b-98f8-3dfa5d4c8aa0)


