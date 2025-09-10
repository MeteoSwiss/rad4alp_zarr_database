#!/bin/sh
#SBATCH -N 1     # nodes requested
#SBATCH -c 4      # cores requested
#SBATCH -o zarr_qpe.stdout.txt # Standard output log
#SBATCH -e zarr_qpe.stderr.txt # Standard error log
#SBATCH -t 23:59:00  # time requested in hour:minute:second
#SBATCH --partition=postproc --exclusive
export PATH=/store_new/mch/msrad/utils/miniconda-wolfensb/envs/pyart/bin/:$PATH
export PYART_CONFIG=/users/wolfensb/pyrad/config/pyart/mch_config.py
CONFIG_FILE="/users/wolfensb/projects/zarr-msrad-db/config/config.yaml"
STARTTIME="20170101"
ENDTIME="20180101"

python3 -u /users/wolfensb/projects/zarr-msrad-db/qpe_to_zarr.py --cfgpath ${CONFIG_FILE} --starttime ${STARTTIME} --endtime ${ENDTIME}

