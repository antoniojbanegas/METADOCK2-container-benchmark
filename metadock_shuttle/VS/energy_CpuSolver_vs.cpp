#include "definitions.h"
#include "energy_common.h"
#include "energy_CpuSolver.h"
#include "energy_CpuSolver_vs.h"
#include "energy_CpuSolver_common.h"
#include "rotation.h"
#include <stdio.h>
#include <math.h>
#include <sys/time.h>
#include <omp.h>

using namespace std;

extern void move_mejora_vs (unsigned int files, type_data *moves_x_h, type_data *moves_y_h, type_data *moves_z_h,  struct param_t param, unsigned int tam, struct metaheuristic_t metaheuristic){
	unsigned int th1;	
	switch (param.mode) {
		case 1:
			th1 = 1;
			break;
		case 2:
			th1 = metaheuristic.Threads1Ini;
			break;
	}					
	omp_set_num_threads (th1);
	#pragma omp parallel for 	
	for (unsigned int i=0; i < files; i++){	
		for (unsigned int j = 0; j < tam;j++)
		{			
			//printf("num_surface %d, NEIIni_selec %d\n",i,j);
			moves_x_h[i*tam + j] += getRealRandomNumber_r(param.max_desp,param.automatic_seed,param.seed,i+j); //Desplazamiento entre -max_desp y max_desp
			moves_y_h[i*tam + j] += getRealRandomNumber_r(param.max_desp,param.automatic_seed,param.seed,i+j);
			moves_z_h[i*tam + j] += getRealRandomNumber_r(param.max_desp,param.automatic_seed,param.seed,i+j);
			//printf("Estoy en Move, coformacion %d\n",i);
			//printf("coformation %d, move_x[%d] = %f, move_y[%d] = %f, move_z[%d] = %f, aleatorio = %f\n",i,i*BLOCK_128+j,moves_x_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_y_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_z_h[i*BLOCK_128+j],2 * frand());
		}
	}

}

extern void rotate_vs (type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, struct param_t param, unsigned int nconformations, struct metaheuristic_t metaheuristic){

	type_data angle, eje[3];
	unsigned int dato, th1;
	type_data local_x, quat_tmp_x, local_y, quat_tmp_y, local_z, quat_tmp_z, local_w, quat_tmp_w ;

	switch (param.mode) {
		case 1:
			th1 = 1;
			break;			
		case 2:
			th1 = metaheuristic.Threads1Ini;
			break;
	}
	omp_set_num_threads (th1);
	#pragma omp parallel for private(quat_tmp_x,quat_tmp_y,quat_tmp_z,quat_tmp_w,eje,angle,local_x,local_y,local_z,local_w)	
	for (unsigned int i=0; i < nconformations;i++)
	{
		quat_tmp_x = quat_x[i];	
		quat_tmp_y = quat_y[i];							
		quat_tmp_z = quat_z[i];							
		quat_tmp_w = quat_w[i];							
		angle = getRealRandomNumber(param.rotation);
		eje[0] = getRealRandomNumber (1);
		eje[1] = getRealRandomNumber (1);
		eje[2] = getRealRandomNumber (1);

		setRotation_cpp (&local_x, &local_y, &local_z, &local_w, angle, eje);				
		composeRotation_cpp (&local_x, &local_y, &local_z, &local_w, &quat_tmp_x, &quat_tmp_y, &quat_tmp_z, &quat_tmp_w, &quat_tmp_x, &quat_tmp_y, &quat_tmp_z, &quat_tmp_w);
		normalize_cpp(&quat_tmp_x, &quat_tmp_y, &quat_tmp_z, &quat_tmp_w );

		quat_x[i] = quat_tmp_x;
		quat_y[i] = quat_tmp_y;
		quat_z[i] = quat_tmp_z;
		quat_w[i] = quat_tmp_w;
		//printf("Estoy en Rotation, conformacion %d, eje[0] = %f, eje[1] = %f, eje[2] = %f, x = %f, y = %f, z= %f, w = %f\n",i,eje[0],eje[1],eje[2],quat_tmp.x,quat_tmp.y,quat_tmp.z,quat_tmp.w);
	}
}

extern void generate_positions_cpp_vs (struct param_t param, struct vectors_t *vectors, struct metaheuristic_t metaheuristic)
{
	
	unsigned int steps,moveType=MOVE;
	steps = 0;
	param.steps = 20;
	
	init_quat(vectors->quat_x,vectors->quat_y,vectors->quat_z,vectors->quat_w,vectors->nconformations);
	while (steps < param.steps){		
		if (moveType == MOVE){			
			move_vs(vectors->files,vectors->move_x,vectors->move_y,vectors->move_z,vectors->ac_x,vectors->ac_y,vectors->ac_z,param,metaheuristic,metaheuristic.NEIIni);
			//moveType = ROTATE;
		}
		if (moveType = ROTATE) {
			rotate_vs(vectors->quat_x,vectors->quat_y,vectors->quat_z,vectors->quat_w,param,vectors->nconformations,metaheuristic);
			//moveType = ROTATE;
		}		
		steps++;
		if (moveType == MOVE) moveType = ROTATE;	
		if (moveType == ROTATE) moveType = MOVE;	
	}
}

extern void generate_positions_cpp_warm_up_vs (struct param_t param, struct vectors_t *vectors, struct metaheuristic_t metaheuristic)
{
	
	unsigned int steps,moveType=MOVE;
	steps = 0;
	param.steps = 2;
	
	init_quat(vectors->quat_x,vectors->quat_y,vectors->quat_z,vectors->quat_w,vectors->nconformations);
	while (steps < param.steps){		
		if (moveType == MOVE){			
			move_vs(vectors->files,vectors->move_x,vectors->move_y,vectors->move_z,vectors->ac_x,vectors->ac_y,vectors->ac_z,param,metaheuristic,metaheuristic.NEIIni);
		}
		if (moveType = ROTATE) {
			rotate(vectors->quat_x,vectors->quat_y,vectors->quat_z,vectors->quat_w,param,vectors->nconformations,metaheuristic);
		}		
		steps++;	
	}
}

extern void move_vs (unsigned int n, type_data *moves_x_h, type_data *moves_y_h, type_data *moves_z_h, type_data ac_x, type_data ac_y, type_data ac_z, struct param_t param, struct metaheuristic_t metaheuristic,unsigned int num){
	
	unsigned int TAM = num;
	unsigned int th1;
	switch (param.mode) {
		case 1:
			th1 = 1;
			break;
		case 2:
			th1 = metaheuristic.Threads1Ini;
			break;
	}
	omp_set_num_threads (th1);
	#pragma omp parallel for 
	for (unsigned int i=0; i < n ; i++){
		for (unsigned int j = 0; j < TAM;j++)
		{			
			moves_x_h[i*TAM + j] = ac_x + getRealRandomNumber(param.max_desp); //Desplazamiento entre -max_desp y max_desp
			moves_y_h[i*TAM + j] = ac_y + getRealRandomNumber(param.max_desp);
			moves_z_h[i*TAM + j] = ac_z + getRealRandomNumber(param.max_desp);
			//printf("Estoy en Move, coformacion %d\n",i);
			//printf("coformation %d, move_x[%d] = %f, move_y[%d] = %f, move_z[%d] = %f, aleatorio = %f\n",i,i*BLOCK_128+j,moves_x_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_y_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_z_h[i*BLOCK_128+j],2 * frand());
		}
	}
}

extern void move_vs_warm_up (unsigned int n, type_data *moves_x_h, type_data *moves_y_h, type_data *moves_z_h, type_data ac_x, type_data ac_y, type_data ac_z, struct param_t param, unsigned int num, int hilos){

        unsigned int TAM = num;
        omp_set_num_threads(hilos);
	#pragma omp parallel for
        for (unsigned int i=0; i < n ; i++){
                for (unsigned int j = 0; j < TAM;j++)
                {
                        moves_x_h[i*TAM + j] = ac_x + getRealRandomNumber(param.max_desp); //Desplazamiento entre -max_desp y max_desp
                        moves_y_h[i*TAM + j] = ac_y + getRealRandomNumber(param.max_desp);
                        moves_z_h[i*TAM + j] = ac_z + getRealRandomNumber(param.max_desp);
                        //printf("Estoy en Move, coformacion %d\n",i);
                        //printf("coformation %d, move_x[%d] = %f, move_y[%d] = %f, move_z[%d] = %f, aleatorio = %f\n",i,i*BLOCK_128+j,moves_x_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_y_h[i*BLOCK_128+j],i*BLOCK_128+j,moves_z_h[i*BLOCK_128+j],2 * frand());
                }
        }
}

extern void forces_CPU_vs_type2 (unsigned int *tor, unsigned int files, struct param_t param, unsigned int atoms_r, struct ligand_params_t *ligand_params, unsigned int nlig, type_data *rec_x, type_data *rec_y, type_data *rec_z, type_data *conformations_x, type_data *conformations_y, type_data *conformations_z, type_data *moves_x, type_data *moves_y, type_data *moves_z, type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, char* rectype, char* ligtype, type_data *ql ,type_data *qr, unsigned int *bonds_r, unsigned int *bonds_l, type_data *energy, unsigned int *nconfs, type_data *weights, struct force_field_param_t *f_params, unsigned int nconformations, struct metaheuristic_t metaheuristic)
{

		type_data term6, dist,temp_sqrt=0,temp_vdw=0, temp_es = 0, temp_hbond = 0, temp_solv = 0, eps, sig, miatomo[3], v[3], w[3], e_es, e_vdw, e_hbond, e_solv, pre_calc, lig_map,tmp_e_es=0,tmp_e_vdw=0,tmp_e_hbond=0,tmp_e_solv=0, term12;
        unsigned int j,i,k,id_conformation;
        unsigned int h1,h2;
        unsigned int total;
        char ind1, ind2;
        type_data qaux_x,qaux_y,qaux_z,qaux_w;
        double tmpconst,tmpconst_h,cA,cB,cC,cD,eps_hb,sig_hb,rA,rB,dxA,dxB,rC,rD,dxC,dxD;
        type_data exponencial;
		type_data solv_asp_1, solv_asp_2, solv_vol_1, solv_vol_2,solv_qasp_1,solv_qasp_2;
        double minus_inv_two_sigma_sqd = -0.5L / (sigma_autodock * sigma_autodock);
        unsigned int tam;// = nconformations / files;
	 if (metaheuristic.NEEImp > 0) tam  = (nconformations * metaheuristic.NEEImp) / files; else tam = nconformations / files;

        type_data difx,dify,difz;
        type_data  mod2x, mod2y, mod2z;
		unsigned int tor_file = tor[files/tam];
		
        switch (param.mode) {
                case 1:
                        h1 = 1;
                        h2 = 1;
                        break;
                case 2:
                        h1 = metaheuristic.Threads1Fit;
                        h2 = metaheuristic.Threads2Fit;
                        break;
        }

        //omp_set_nested(1);
        omp_set_num_threads (h1);
        #pragma omp parallel for private (id_conformation,dist,temp_es,temp_vdw,temp_hbond,e_es,e_vdw,e_hbond,miatomo,ind1,ind2,qaux_x,qaux_y,qaux_z,qaux_w,difx,dify,difz,mod2x,mod2y,mod2z,eps,sig,eps_hb,tmpconst,sig_hb,term6,v,w,solv_asp_1,solv_vol_1,solv_asp_2,solv_vol_2,pre_calc,lig_map,e_solv,temp_solv,exponencial,cA,cB,cC,cD,dxA,dxB,dxC,dxD,rA,rB,rC,rD,term12,tmp_e_es,tmp_e_vdw,tmp_e_solv,tmp_e_hbond)
	for (unsigned int k = 0; k < nconformations; k++)
        {
            temp_vdw = 0;
            id_conformation = nconfs[k];
            //printf("atoms %d\n",ligand_params[k/tam].atoms);
			for(unsigned int i=0;i<ligand_params[k/tam].atoms;i++)
			{                                       // "j" is related with nparticles of receptor
                ind1 = ligtype[k*nlig + i];
				solv_asp_1 = f_params[ind1].asp;
                solv_vol_1 = f_params[ind1].vol;
                qaux_x = quat_x[id_conformation];
                qaux_y = quat_y[id_conformation];
                qaux_z = quat_z[id_conformation];
                qaux_w = quat_w[id_conformation];
                rotate3DPoint_cpp (&qaux_x,&qaux_y,&qaux_z,&qaux_w,&conformations_x[(id_conformation*nlig)+i],&conformations_y[(id_conformation*nlig)+i],&conformations_z[(id_conformation*nlig)+i],miatomo);
                miatomo[0] += moves_x[id_conformation];
                miatomo[1] += moves_y[id_conformation];
                miatomo[2] += moves_z[id_conformation];

                for(unsigned int j=0;j<atoms_r;j++)
                {
                    e_es = 0;
                    e_vdw = 0;
                    e_hbond = 0;
					e_solv = 0;
                    // "i" is related with nparticles of ligand
                    ind2 = rectype[j];
					solv_asp_2 = f_params[ind2].asp;
	                solv_vol_2 = f_params[ind2].vol;
                    difx= rec_x[j] - miatomo[0];
                    dify= rec_y[j] - miatomo[1];
                    difz= rec_z[j] - miatomo[2];
                    mod2x=difx*difx;
                    mod2y=dify*dify;
                    mod2z=difz*difz;

                    difx=mod2x+mod2y+mod2z;
                    dist = sqrtf(difx);
					exponencial = exp(minus_inv_two_sigma_sqd * difx) * weights[3];
					
					double dato_eij = calc_ddd_Mehler_Solmajer(dist,APPROX_ZERO);
                    //printf("e(rij) = %f\n",dato_eij);
                    eps = sqrt(f_params[ind1].epsilon * f_params[ind2].epsilon);
                    sig = ((f_params[ind1].sigma + f_params[ind2].sigma))*0.5L;
                    eps_hb =  (f_params[ind1].epsilon_h +  f_params[ind2].epsilon_h);//  * a_scoring.p_hbond;
                    sig_hb = ((f_params[ind1].sigma_h + f_params[ind2].sigma_h));//*0.5L;
                    //dist = clamp(dist, (RMIN_ELEC*RMIN_ELEC));

                    tmpconst = eps / (double)(xA - xB);
                    tmpconst_h = eps_hb / (double)(xC - xD);

                    cA =  tmpconst * pow( (double)sig, (double)xA ) * xB;
                    cB =  tmpconst * pow( (double)sig, (double)xB ) * xA;

                    cC =  tmpconst_h * pow( (double)sig_hb, (double)xC ) * xD;
                    cD =  tmpconst_h * pow( (double)sig_hb, (double)xD ) * xC;

                    dxA = (double) xA;
                    dxB = (double) xB;
                    dxC = (double) xC;
                    dxD = (double) xD;

                    rA = pow( dist, dxA);
                    rB = pow( dist, dxB);
                    rC = pow( dist, dxC);
                    rD = pow( dist, dxD);

                    term6 = cB / rB;//pow((double)dist, (double)xB);
                    term12 = cA / rA;//pow((double)dist, (double)xA);
                    e_es = (1.0 / (dato_eij * dist)) * qr[j] * ELECSCALE * weights[2];
                    e_vdw = term12 - term6;

                    if (dist < 8)
                    {
                        pre_calc = ((solv_asp_1 * solv_vol_2)  + ((solv_asp_2 + qsolpar * fabs(qr[j])) * solv_vol_1)) * exponencial;// * a_scoring.p_desolv;
                        lig_map = qsolpar * solv_vol_2 * exponencial;
                        e_solv = pre_calc + lig_map;
                    }
					
					if ((dist > 0) && (dist < 8) && (ind1 == OXI || ind1 == NIT2 || ind1 == AZU)){
                        if (ind2 == HBOND){
                            //printf("Hola\n");
                            sub_h(miatomo, miatomo + 1, miatomo + 2,  rec_x + j, rec_y + j, rec_z + j, v);
                            sub_h(&(rec_x[bonds_r[MAXBOND * j]]), &(rec_y[bonds_r[MAXBOND * j]]),&(rec_z[bonds_r[MAXBOND * j]]),rec_x + j, rec_y + j, rec_z + j, w);
                            double cosT = cosTheta_h (v, w);

                            if ( cosT < 0.0 ){
                                double sinT = sqrt(1.0-cosT*cosT);
                                e_hbond = sinT * ((cC / rC) - (cD / rD) + cosT);
                                //printf("e_b %f\n",e_hbond);
                            }
							// printf("e_b %f\n",e_hbond);
                        }
                    }
                    if ((dist > 0) && (dist < 8) &&  ind1 == HBOND){
                        //printf("Hola\n");
                        if (ind2 == OXI || ind2 == NIT2 || ind2 == AZU){
                            //printf("Hola\n");
                            sub_h(&(conformations_x[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_y[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_z[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), miatomo, miatomo + 1, miatomo + 2, v);
                            sub_h(rec_x + j, rec_y + j, rec_z + j,miatomo, miatomo + 1, miatomo + 2, w);
							
                            double cosT = cosTheta_h (v, w);

                            if ( cosT < 0.0 ){
                                double sinT = sqrtf(1.0-cosT*cosT);
                                e_hbond += sinT * ((cC / rC) - (cD / rD) + cosT);
                                //printf("e_b %f\n",e_hbond);
                            }
                        }
                    }
                    tmp_e_es += e_es;
                    tmp_e_vdw += e_vdw;
                    tmp_e_hbond += e_hbond;
                    tmp_e_solv += e_solv;
		}
		temp_es += (tmp_e_es * ql[i]);
                temp_vdw += tmp_e_vdw;
                temp_hbond += tmp_e_hbond;
                temp_solv += (tmp_e_solv * fabs(ql[i]) );
                tmp_e_es=0;
                tmp_e_vdw=0;
                tmp_e_hbond=0;
                tmp_e_solv=0;	
            }
            energy[k] = (temp_es) + (temp_vdw * weights[0]) + (temp_hbond * weights[1]) + (temp_solv) + (tor_file * weights[4]);
            temp_es = 0;
            temp_vdw = 0;
            temp_hbond = 0;
			temp_solv = 0;
        }	
}


extern void forces_CPU_vs_type1 (unsigned int *tor, unsigned int files, struct param_t param, unsigned int atoms_r, struct ligand_params_t *ligand_params, unsigned int nlig, type_data *rec_x, type_data *rec_y, type_data *rec_z, type_data *conformations_x, type_data *conformations_y, type_data *conformations_z, type_data *moves_x, type_data *moves_y, type_data *moves_z, type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, char* rectype, char* ligtype, type_data *ql ,type_data *qr, unsigned int *bonds_r, unsigned int *bonds_l, type_data *energy, unsigned int *nconfs, type_data *weights, struct force_field_param_t *f_params, unsigned int nconformations, struct metaheuristic_t metaheuristic)
{
        type_data term6, dist,temp_sqrt=0,temp_vdw=0, temp_es = 0, temp_hbond = 0, eps, sig, miatomo[3], v[3], w[3], e_es, e_vdw, e_hbond, e_solv, temp_solv = 0, pre_calc, lig_map;
        unsigned int j,i,k,id_conformation,h1,h2;
        unsigned int total;
        char ind1, ind2;
        type_data qaux_x, qaux_y, qaux_z, qaux_w;
        unsigned int tam;// = nconformations / files;
	 if (metaheuristic.NEEImp > 0) tam  = (nconformations * metaheuristic.NEEImp) / files; else tam = nconformations / files;

	type_data solv_asp_1, solv_asp_2, solv_vol_1, solv_vol_2,solv_qasp_1,solv_qasp_2;
        double minus_inv_two_sigma_sqd = -0.5L / (sigma_autodock * sigma_autodock);
        type_data exponencial;

        type_data difx,dify,difz;
        type_data  mod2x, mod2y, mod2z;
	unsigned int tor_file = tor[files/tam];
        switch (param.mode) {
                case 1:
                        h1 = 1;
                        h2 = 1;
                        break;
                case 2:
                        h1 = metaheuristic.Threads1Fit;
                        h2 = metaheuristic.Threads2Fit;
                        break;
        }

        //omp_set_nested(1);
        omp_set_num_threads (h1);
        #pragma omp parallel for private (id_conformation,dist,temp_es,temp_vdw,temp_hbond,e_es,e_vdw,e_hbond,miatomo,ind1,ind2,qaux_x,qaux_y,qaux_z,qaux_w,difx,dify,difz,mod2x,mod2y,mod2z,eps,sig,term6,v,w,solv_asp_1,solv_vol_1,solv_asp_2,solv_vol_2,pre_calc,lig_map,e_solv,temp_solv,exponencial)
        for (unsigned int k = 0; k < nconformations; k++)
        {
                temp_vdw = 0;
                id_conformation = nconfs[k];
                //printf("atoms %d\n",ligand_params[k/tam].atoms);
		for(unsigned int i=0;i<ligand_params[k/tam].atoms;i++)
                {                                       // "j" is related with nparticles of receptor
                        ind1 = ligtype[k*nlig + i];
			solv_asp_1 = f_params[ind1].asp;
                        solv_vol_1 = f_params[ind1].vol;
                        qaux_x = quat_x[id_conformation];
                        qaux_y = quat_y[id_conformation];
                        qaux_z = quat_z[id_conformation];
                        qaux_w = quat_w[id_conformation];
                        rotate3DPoint_cpp (&qaux_x,&qaux_y,&qaux_z,&qaux_w,&conformations_x[(id_conformation*nlig)+i],&conformations_y[(id_conformation*nlig)+i],&conformations_z[(id_conformation*nlig)+i],miatomo);
                        miatomo[0] += moves_x[id_conformation];
                        miatomo[1] += moves_y[id_conformation];
                        miatomo[2] += moves_z[id_conformation];

                        for(unsigned int j=0;j<atoms_r;j++)
                        {
                                e_es = 0;
                                e_vdw = 0;
                                e_hbond = 0;
				e_solv = 0;
                                // "i" is related with nparticles of ligand
                                ind2 = rectype[j];
				solv_asp_2 = f_params[ind2].asp;
	                        solv_vol_2 = f_params[ind2].vol;
                                difx= rec_x[j] - miatomo[0];
                                dify= rec_y[j] - miatomo[1];
                                difz= rec_z[j] - miatomo[2];
                                mod2x=difx*difx;
                                mod2y=dify*dify;
                                mod2z=difz*difz;

                                difx=mod2x+mod2y+mod2z;
                                dist = sqrtf(difx);
				exponencial = exp(minus_inv_two_sigma_sqd * difx) * weights[3];
                                //eps = sqrtf(vdw_params[ind1].epsilon * vdw_params[ind2].epsilon);
                                //sig = vdw_params[ind1].sigma * vdw_params[ind2].sigma;
                                eps = sqrtf(f_params[ind1].epsilon * f_params[ind2].epsilon);
                                sig = f_params[ind1].sigma * f_params[ind2].sigma;

                                term6 = sig / difx;

                                term6 = term6 * term6 * term6;
                                e_es = ql[k*nlig + i] * (1/dist) * qr[j];
                                //e_vdw = 4.0 * eps * term6 * (term6 - 1.0);
				 if (dist > 0.05) e_vdw = 4.0 * eps * term6 * (term6 - 1.0); else e_vdw=10000000;
                                //printf("i %d j %d temp_es %f temp_vdw %f \n",i,j,temp_es,temp_vdw);
				pre_calc = ((solv_asp_1 * solv_vol_2)  + ((solv_asp_2 + qsolpar * fabs(qr[j])) * solv_vol_1)) * exponencial;
                                lig_map = qsolpar * solv_vol_2 * exponencial;
                                e_solv = pre_calc + lig_map;

				if (dist > 0.18 && dist < 0.39 && (ind1 == OXI || ind1 == NIT2 || ind1 == AZU)){
                                        if (ind2 == HBOND){
                                                sub_h(miatomo, miatomo + 1, miatomo + 2,  rec_x + j, rec_y + j, rec_z + j, v);
                                                sub_h(&(rec_x[bonds_r[MAXBOND * j]]), &(rec_y[bonds_r[MAXBOND * j]]),&(rec_z[bonds_r[MAXBOND * j]]),rec_x + j, rec_y + j, rec_z + j, w);
                                                type_data cosT = cosTheta_h (v, w);
                                                if ( cosT < 0.0 ){
                                                        type_data sinT = sqrt(1.0-cosT*cosT);
                                                        e_vdw *= sinT;
                                                        dify = difx * difx * difx * difx * difx ;
                                                        //e_hbond = -cosT * ( hbond_params[ind1].c12 / (dify*difx)  -  hbond_params[ind1].c10 / dify) ;
                                                        e_hbond = -cosT * ( f_params[ind1].epsilon_h / (dify*difx)  -  f_params[ind1].sigma_h / dify) ;
                                                }
                                        }

                                }
                                if (dist > 0.18 && dist < 0.39 &&  ind1 == HBOND){
                                        if (ind2 == OXI || ind2 == NIT2 || ind2 == AZU){
                                                sub_h(&(conformations_x[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_y[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_z[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), miatomo, miatomo + 1, miatomo + 2, v);
                                                sub_h(rec_x + j, rec_y + j, rec_z + j,miatomo, miatomo + 1, miatomo + 2, w);

                                                type_data cosT = cosTheta_h (v, w);
                                                if ( cosT < 0.0 ){
                                                        type_data sinT = sqrt(1.0-cosT*cosT);
                                                        e_vdw *= sinT;
                                                        dify = difx * difx * difx * difx * difx;
                                                        //e_hbond += -cosT * (hbond_params[ind2].c12 / (dify*difx) - hbond_params[ind2].c10 / dify );
                                                        e_hbond += -cosT * (f_params[ind2].epsilon_h / (dify*difx) - f_params[ind2].sigma_h / dify );
                                                }
                                        }
                                }
                                temp_es += e_es;
                                temp_vdw += e_vdw;
                                temp_hbond += e_hbond;
				temp_solv += e_solv;
                        }
			temp_solv *= fabs(ql[i]);
                }
                energy[k] = ((temp_es * ES_CONSTANT * weights[2]) + (temp_vdw * weights[0]) + (temp_hbond * weights[1]) + (temp_solv) + (tor_file * weights[4]));
                temp_es = 0;
                temp_vdw = 0;
                temp_hbond = 0;
		temp_solv = 0;
        }
}


extern void forces_CPU_vs (unsigned int files, struct param_t param, unsigned int atoms_r, struct ligand_params_t *ligand_params, unsigned int nlig, type_data *rec_x, type_data *rec_y, type_data *rec_z, type_data *conformations_x, type_data *conformations_y, type_data *conformations_z, type_data *moves_x, type_data *moves_y, type_data *moves_z, type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, char* rectype, char* ligtype, type_data *ql ,type_data *qr, unsigned int *bonds_r, unsigned int *bonds_l, type_data *energy, unsigned int *nconfs, type_data *weights, struct force_field_param_t *f_params, unsigned int nconformations, struct metaheuristic_t metaheuristic)
{
	type_data term6, dist,temp_sqrt=0,temp_vdw=0, temp_es = 0, temp_hbond = 0, eps, sig, miatomo[3], v[3], w[3], e_es, e_vdw, e_hbond;
	unsigned int j,i,k,id_conformation,h1,h2;
	unsigned int total;
	char ind1, ind2;
	type_data qaux_x, qaux_y, qaux_z, qaux_w;
	unsigned int tam;

	if (metaheuristic.NEEImp > 0) tam  = (nconformations * metaheuristic.NEEImp) / files; else tam = nconformations / files;

	type_data difx,dify,difz;
	type_data  mod2x, mod2y, mod2z;	

	switch (param.mode) {
		case 1:
			h1 = 1;
			h2 = 1;
			break;
		case 2:
			h1 = metaheuristic.Threads1Fit;
			h2 = metaheuristic.Threads2Fit;
			break;
	}
						
	//omp_set_nested(1);
	omp_set_num_threads (h1);
	#pragma omp parallel for private (id_conformation, dist,temp_es,temp_vdw,temp_hbond,e_es,e_vdw,e_hbond,miatomo,ind1,ind2,qaux_x,qaux_y,qaux_z,qaux_w,difx,dify,difz,mod2x,mod2y,mod2z,eps,sig,term6,v,w)	
	for (unsigned int k = 0; k < nconformations; k++)
	{		
		temp_vdw = 0;
		id_conformation = nconfs[k];		
		//printf("atoms %d %d\n",ligand_params[k/tam].atoms,id_conformation);	
		for(unsigned int i=0;i<ligand_params[k/tam].atoms;i++)
		{					// "j" is related with nparticles of receptor	
			ind1 = ligtype[k*nlig + i];
			qaux_x = quat_x[id_conformation];
			qaux_y = quat_y[id_conformation];
			qaux_z = quat_z[id_conformation];
			qaux_w = quat_w[id_conformation];
			rotate3DPoint_cpp (&qaux_x,&qaux_y,&qaux_z,&qaux_w,&conformations_x[(id_conformation*nlig)+i],&conformations_y[(id_conformation*nlig)+i],&conformations_z[(id_conformation*nlig)+i],miatomo);
			miatomo[0] += moves_x[id_conformation];
			miatomo[1] += moves_y[id_conformation];
			miatomo[2] += moves_z[id_conformation];
					
			for(unsigned int j=0;j<atoms_r;j++)
			{	
				e_es = 0;
				e_vdw = 0;
				e_hbond = 0;
				// "i" is related with nparticles of ligand
				ind2 = rectype[j];
				difx= rec_x[j] - miatomo[0];
				dify= rec_y[j] - miatomo[1];
				difz= rec_z[j] - miatomo[2];
				mod2x=difx*difx;
				mod2y=dify*dify;
				mod2z=difz*difz;
					
				difx=mod2x+mod2y+mod2z;
				dist = sqrtf(difx);
				//eps = sqrtf(vdw_params[ind1].epsilon * vdw_params[ind2].epsilon);
				//sig = vdw_params[ind1].sigma * vdw_params[ind2].sigma;
				eps = sqrtf(f_params[ind1].epsilon * f_params[ind2].epsilon);
				sig = f_params[ind1].sigma * f_params[ind2].sigma;
							
				term6 = sig / difx;
				
				term6 = term6 * term6 * term6; 						
				e_es = ql[k*nlig + i] * (1/dist) * qr[j];
				e_vdw = 4.0 * eps * term6 * (term6 - 1.0);
				 if (dist > 0.05) e_vdw = 4.0 * eps * term6 * (term6 - 1.0); else e_vdw=10000000;
				//printf("i %d j %d temp_es %f temp_vdw %f \n",i,j,temp_es,temp_vdw);	
						
				if (dist > 0.18 && dist < 0.39 && (ind1 == OXI || ind1 == NIT2 || ind1 == AZU)){
					if (ind2 == HBOND){
						sub_h(miatomo, miatomo + 1, miatomo + 2,  rec_x + j, rec_y + j, rec_z + j, v);
						sub_h(&(rec_x[bonds_r[MAXBOND * j]]), &(rec_y[bonds_r[MAXBOND * j]]),&(rec_z[bonds_r[MAXBOND * j]]),rec_x + j, rec_y + j, rec_z + j, w);
						type_data cosT = cosTheta_h (v, w);
						if ( cosT < 0.0 ){
							type_data sinT = sqrt(1.0-cosT*cosT);
							e_vdw *= sinT;
							dify = difx * difx * difx * difx * difx ;
							//e_hbond = -cosT * ( hbond_params[ind1].c12 / (dify*difx)  -  hbond_params[ind1].c10 / dify) ;
							e_hbond = -cosT * ( f_params[ind1].epsilon_h / (dify*difx)  -  f_params[ind1].sigma_h / dify) ;
						}	
					}

				}
				if (dist > 0.18 && dist < 0.39 &&  ind1 == HBOND){
					if (ind2 == OXI || ind2 == NIT2 || ind2 == AZU){
						sub_h(&(conformations_x[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_y[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_z[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), miatomo, miatomo + 1, miatomo + 2, v);		
						sub_h(rec_x + j, rec_y + j, rec_z + j,miatomo, miatomo + 1, miatomo + 2, w);

						type_data cosT = cosTheta_h (v, w);
						if ( cosT < 0.0 ){
							type_data sinT = sqrt(1.0-cosT*cosT);
							e_vdw *= sinT;
							dify = difx * difx * difx * difx * difx;
							//e_hbond += -cosT * (hbond_params[ind2].c12 / (dify*difx) - hbond_params[ind2].c10 / dify );
							e_hbond += -cosT * (f_params[ind2].epsilon_h / (dify*difx) - f_params[ind2].sigma_h / dify );
						}
					}
				}
				temp_es += e_es;
				temp_vdw += e_vdw;
				temp_hbond += e_hbond; 
			}					
		}
		energy[k] = ((temp_es * ES_CONSTANT * weights[2]) + (temp_vdw * weights[0]) + (temp_hbond * weights[1]));	
		temp_es = 0;
		temp_vdw = 0;
		temp_hbond = 0;
	}
}


extern void ForcesCpuSolver_vs(unsigned int *tor, unsigned int nlig, unsigned int files, struct param_t param, struct receptor_t proteina, struct ligand_params_t *ligand_params, type_data *conformations_x, type_data *conformations_y, type_data *conformations_z, type_data *move_x, type_data *move_y, type_data *move_z, type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, char *ligtype, type_data *ql, unsigned int *bonds, type_data *energy, unsigned int *nconfs, type_data *weights, struct force_field_param_t *f_params, unsigned int nconformations, struct metaheuristic_t metaheuristic)
{
	struct timeval start;
	struct timeval stop;
	unsigned long elapsed;

	gettimeofday(&start,NULL);

	switch (param.scoring_function_type)
	{ 
		case 0:	
			forces_CPU_vs(files,param,proteina.atoms,ligand_params,nlig,proteina.rec_x,proteina.rec_y,proteina.rec_z,conformations_x,conformations_y,conformations_z,move_x,move_y,move_z,quat_x,quat_y,quat_z,quat_w,proteina.rectype,ligtype,ql,proteina.qr,proteina.bonds,bonds,energy,nconfs,weights,f_params,nconformations,metaheuristic);
			break;
		case 1:
			forces_CPU_vs_type1(tor,files,param,proteina.atoms,ligand_params,nlig,proteina.rec_x,proteina.rec_y,proteina.rec_z,conformations_x,conformations_y,conformations_z,move_x,move_y,move_z,quat_x,quat_y,quat_z,quat_w,proteina.rectype,ligtype,ql,proteina.qr,proteina.bonds,bonds,energy,nconfs,weights,f_params,nconformations,metaheuristic);
                        break;
		case 2:
			forces_CPU_vs_type2(tor,files,param,proteina.atoms,ligand_params,nlig,proteina.rec_x,proteina.rec_y,proteina.rec_z,conformations_x,conformations_y,conformations_z,move_x,move_y,move_z,quat_x,quat_y,quat_z,quat_w,proteina.rectype,ligtype,ql,proteina.qr,proteina.bonds,bonds,energy,nconfs,weights,f_params,nconformations,metaheuristic);
                        break;
	}
	
	gettimeofday(&stop,NULL);
	elapsed = 1000000 * (stop.tv_sec - start.tv_sec);
	elapsed += stop.tv_usec - start.tv_usec;
	
	//for (int i=0;i<n;i++) total += energy[i];
	//printf ("Total Energy: %f\n",total);	
	//printf("Energy[0] = %f\n",energy.energy[0]);
	//printf ("Processing time: %f (ms)\n", elapsed/1000.);
}

extern void forces_CPU_vs_warm_up (unsigned int files, struct param_t param, unsigned int atoms_r, struct ligand_params_t *ligand_params, unsigned int nlig, type_data *rec_x, type_data *rec_y, type_data *rec_z, type_data *conformations_x, type_data *conformations_y, type_data *conformations_z, type_data *moves_x, type_data *moves_y, type_data *moves_z, type_data *quat_x, type_data *quat_y, type_data *quat_z, type_data *quat_w, char* rectype, char* ligtype, type_data *ql ,type_data *qr, unsigned int *bonds_r, unsigned int *bonds_l, type_data *energy, unsigned int *nconfs, type_data *weights, struct force_field_param_t *f_params, unsigned int nconformations, int hilos)
{
        type_data term6, dist,temp_sqrt=0,temp_vdw=0, temp_es = 0, temp_hbond = 0, eps, sig, miatomo[3], v[3], w[3], e_es, e_vdw, e_hbond;
        unsigned int j,i,k,id_conformation,h1,h2;
        unsigned int total;
        char ind1, ind2;
        type_data qaux_x, qaux_y, qaux_z, qaux_w;
        unsigned int tam = nconformations / files;

        type_data difx,dify,difz;
        type_data  mod2x, mod2y, mod2z;

        //omp_set_nested(1);
        omp_set_num_threads (hilos);
        #pragma omp parallel for private (id_conformation, dist,temp_es,temp_vdw,temp_hbond,e_es,e_vdw,e_hbond,miatomo,ind1,ind2,qaux_x,qaux_y,qaux_z,qaux_w,difx,dify,difz,mod2x,mod2y,mod2z,eps,sig,term6,v,w)
        for (unsigned int k = 0; k < nconformations; k++)
        {
		temp_vdw = 0;
                id_conformation = nconfs[k];
                //printf("atoms %d\n",ligand_params[k/tam].atoms);
                for(unsigned int i=0;i<ligand_params[k/tam].atoms;i++)
                {                                       // "j" is related with nparticles of receptor
                        ind1 = ligtype[k*nlig + i];
                        qaux_x = quat_x[id_conformation];
                        qaux_y = quat_y[id_conformation];
                        qaux_z = quat_z[id_conformation];
                        qaux_w = quat_w[id_conformation];
                        rotate3DPoint_cpp (&qaux_x,&qaux_y,&qaux_z,&qaux_w,&conformations_x[(id_conformation*nlig)+i],&conformations_y[(id_conformation*nlig)+i],&conformations_z[(id_conformation*nlig)+i],miatomo);
                        miatomo[0] += moves_x[id_conformation];
                        miatomo[1] += moves_y[id_conformation];
                        miatomo[2] += moves_z[id_conformation];

                        for(unsigned int j=0;j<atoms_r;j++)
                        {
                                e_es = 0;
                                e_vdw = 0;
                                e_hbond = 0;
                                // "i" is related with nparticles of ligand
                                ind2 = rectype[j];
                                difx= rec_x[j] - miatomo[0];
                                dify= rec_y[j] - miatomo[1];
                                difz= rec_z[j] - miatomo[2];
                                mod2x=difx*difx;
                                mod2y=dify*dify;
                                mod2z=difz*difz;

                                difx=mod2x+mod2y+mod2z;
                                dist = sqrtf(difx);
                                //eps = sqrtf(vdw_params[ind1].epsilon * vdw_params[ind2].epsilon);
                                //sig = vdw_params[ind1].sigma * vdw_params[ind2].sigma;
				eps = sqrtf(f_params[ind1].epsilon * f_params[ind2].epsilon);
				sig = f_params[ind1].sigma * f_params[ind2].sigma;

                                term6 = sig / difx;

                                term6 = term6 * term6 * term6;
                                e_es = ql[k*nlig + i] * (1/dist) * qr[j];
                                //e_vdw = 4.0 * eps * term6 * (term6 - 1.0);
				 if (dist > 0.05) e_vdw = 4.0 * eps * term6 * (term6 - 1.0); else e_vdw=10000000;
                                //printf("i %d j %d temp_es %f temp_vdw %f \n",i,j,temp_es,temp_vdw);
if (dist > 0.18 && dist < 0.39 && (ind1 == OXI || ind1 == NIT2 || ind1 == AZU)){
                                        if (ind2 == HBOND){
                                                sub_h(miatomo, miatomo + 1, miatomo + 2,  rec_x + j, rec_y + j, rec_z + j, v);
                                                sub_h(&(rec_x[bonds_r[MAXBOND * j]]), &(rec_y[bonds_r[MAXBOND * j]]),&(rec_z[bonds_r[MAXBOND * j]]),rec_x + j, rec_y + j, rec_z + j, w);
                                                type_data cosT = cosTheta_h (v, w);
                                                if ( cosT < 0.0 ){
                                                        type_data sinT = sqrt(1.0-cosT*cosT);
                                                        e_vdw *= sinT;
                                                        dify = difx * difx * difx * difx * difx ;
                                                        //e_hbond = -cosT * ( hbond_params[ind1].c12 / (dify*difx)  -  hbond_params[ind1].c10 / dify) ;
							e_hbond = -cosT * ( f_params[ind1].epsilon_h / (dify*difx)  -  f_params[ind1].sigma_h / dify) ;
                                                }
                                        }

                                }
                                if (dist > 0.18 && dist < 0.39 &&  ind1 == HBOND){
                                        if (ind2 == OXI || ind2 == NIT2 || ind2 == AZU){
                                                sub_h(&(conformations_x[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_y[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), &(conformations_z[(id_conformation*nlig)+bonds_l[id_conformation*nlig*MAXBOND + MAXBOND*i]]), miatomo, miatomo + 1, miatomo + 2, v);
                                                sub_h(rec_x + j, rec_y + j, rec_z + j,miatomo, miatomo + 1, miatomo + 2, w);

                                                type_data cosT = cosTheta_h (v, w);
                                                if ( cosT < 0.0 ){
                                                        type_data sinT = sqrt(1.0-cosT*cosT);
                                                        e_vdw *= sinT;
                                                        dify = difx * difx * difx * difx * difx;
                                                        //e_hbond += -cosT * (hbond_params[ind2].c12 / (dify*difx) - hbond_params[ind2].c10 / dify );
							e_hbond += -cosT * (f_params[ind2].epsilon_h / (dify*difx) - f_params[ind2].sigma_h / dify );
                                                }
                                        }
                                }
                                temp_es += e_es;
                                temp_vdw += e_vdw;
                                temp_hbond += e_hbond;
                        }
                }
                energy[k] = ((temp_es * ES_CONSTANT * weights[2]) + (temp_vdw * weights[0]) + (temp_hbond * weights[1]));
                temp_es = 0;
                temp_vdw = 0;
                temp_hbond = 0;
        }
}


