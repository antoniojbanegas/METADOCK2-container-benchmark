#!/bin/bash
#./metadock-copia.sh -BD config-bd-1.met force_field.dat pdbqt_dir ./output-2bsm-1/ input/2bsm_rec.mol2 input/2bsm_lig.mol2
#./metadock-copia.sh -BD config-bd-2.met force_field.dat pdbqt_dir ./output-2bsm-2/ input/2bsm_rec.mol2 input/2bsm_lig.mol2
#./metadock-copia.sh -BD config-bd-3.met force_field.dat pdbqt_dir ./output-2bsm-3/ input/2bsm_rec.mol2 input/2bsm_lig.mol2
./metadock-copia.sh -BD config-bd-1.met force_field.dat pdbqt_dir ./output-ace-1/ input/ace.mol2 input/ace-xtal-lig.mol2
./metadock-copia.sh -BD config-bd-2.met force_field.dat pdbqt_dir ./output-ace-2/ input/ace.mol2 input/ace-xtal-lig.mol2
./metadock-copia.sh -BD config-bd-3.met force_field.dat pdbqt_dir ./output-ace-3/ input/ace.mol2 input/ace-xtal-lig.mol2
