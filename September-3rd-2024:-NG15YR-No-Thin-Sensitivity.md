Today, I was able to successfully create the NANOGrav 15yr sensitivity curve with no removal of times of arrival within the data (no thinning). Note that we are using the full observational frequencies for the power found within the GWB and the IRN:
![sc_h_c](https://github.com/user-attachments/assets/6bdae115-fae2-4683-86ed-afad12cc62ba)

## Memory Usage Plot
![mem_time](https://github.com/user-attachments/assets/22bea93c-1414-4fac-9f02-d9f4a06baff9)

Due to the large memory usage required, the program was ran on NOVUS using the following resource settings:\
`srun --nodes=1  --exclusive --time=24:00:00 --mem=0 -A hazboun -p hazboun.q --pty bash -i`

## Total Memory Usage Per Pulsar of Entire Computation Process
![mem_bar_total](https://github.com/user-attachments/assets/581031be-981a-40b7-b4df-25a76b6bb293)

## Total Time Usage Per Pulsar of Entire Computation Process
![time_bar_total](https://github.com/user-attachments/assets/00298ea7-30bf-4402-b536-62085aa22725)

The following Zip folder contains all the profile data collected during the run, including a file containing the characteristic strain values collected, and scripts used:\
[Profile_Data 15yr_full_freq_full_thin.zip](https://github.com/user-attachments/files/16874864/Profile_Data.15yr_full_freq_full_thin.zip)