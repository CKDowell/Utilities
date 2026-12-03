# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 15:15:54 2024

@author: dowel
"""

import numpy as np
import pickle
from scipy import signal as sg
import pandas as pd
from analysis_funs.utilities import funcs as fn

from scipy.optimize import curve_fit
import matplotlib.pyplot as plt 
from scipy import stats
import analysis_funs.utilities.funcs as fc
from pingouin import circ_corrcc
from pathlib import Path
#%%
class utils_general():
    def __init__(self):
        self.version = 2401016
        
        
    def get_folder(tpath):
        # Function gets folders within folder
        return [x.name for x in Path(tpath).iterdir() if x.is_dir()]
        
    def boxcar_sum(data,bins):
        cv = np.ones(bins)
        dataout = np.convolve(data,cv,'same')
        return dataout
    def dual_gaussianfit(data,bins,plot=False):
        y,x = np.histogram(data,bins=bins)
        x = x[1:]-np.mean(np.diff(x))
        def gauss(x,mu,sigma,A):
            return A*np.exp(-(x-mu)**2/2/sigma**2)
        def bimodal(x,mu1,sigma1,A1,mu2,sigma2,A2):
            return gauss(x,mu1,sigma1,A1)+gauss(x,mu2,sigma2,A2)
        
        expected = (1,.2,250,2,.2,125)
        params,cov= curve_fit(bimodal,x,y,expected)
        sigma = np.sqrt(np.diag(cov))
        if plot:
            plt.plot(x,y,color='k')
            plt.plot(x,bimodal(x,*params),color='r')
        return params
    
    
    def circ_mse(y,ypred):
        def circ_subtract(a,b):
            adiff = a-b
            sindiff = np.sin(adiff)
            cosdiff = np.cos(adiff)
            return np.arctan2(sindiff,cosdiff)
        
        return np.mean(1-np.cos(circ_subtract(y,ypred)))
    
    @staticmethod
    def circ_subtract(a,b):
        adiff = a-b
        sindiff = np.sin(adiff)
        cosdiff = np.cos(adiff)
        return np.arctan2(sindiff,cosdiff)
    def circ_sum(a,axis=0):
        a =np.sum(a,axis=axis)
        acos = np.cos(a)
        asin = np.sin(a)
        return np.arctan2(asin,acos)
    def circ_covariance(x):
        xi = np.exp(1j*x)
        xm = np.mean(xi)
        x_dev = x-xm
        cov_matrix = (x_dev.conj().T @ x_dev)/x.shape[0]
        return np.abs(cov_matrix)
    def circ_vel(x,t,smooth=False,winlength=10,polyorder=3):
        xuw = np.unwrap(x)
        if smooth:
            xuw = sg.savgol_filter(xuw,winlength,polyorder)
        
        dxuw = np.diff(xuw)
        dt = np.mean(np.diff(t))
        return dxuw/dt
    def savgol_circ(x,winlength,polyorder):
        xuw = fc.unwrap(x)
        
        xuws = sg.savgol_filter(xuw,winlength,polyorder)
        xsmooth = fc.wrap(xuws)
        return xsmooth
    def boxcar_circ(x,winlength):
        xuw = fc.unwrap(x)
        kernel = np.ones(winlength) / winlength
        # Apply zero-phase filtering
        xuws =  sg.filtfilt(kernel, [1], xuw, padlen=3*(max(len(kernel), 1)-1))
        
        xsmooth = fc.wrap(xuws)
        return xsmooth
    def round_to_sig_figs(x, sig_figs):
        # if x == 0:
        #     return 0
        
        # if len(x)==0:
        #     return np.nan
        return np.round(x, sig_figs - int(np.floor(np.log10(abs(x)))) - 1)
    
    
    def get_still(velthresh,vel,merg_thresh=3,minsize=2):
        
        still = vel<velthresh
        output = np.zeros(len(still),dtype=int)
        blocks,blocksize = utils_general.find_blocks(still,mergeblocks=True,merg_threshold=merg_thresh)
        blocks = blocks[blocksize>minsize]
        blocksize = blocksize[blocksize>minsize]
        for i,b in enumerate(blocks):
            dx = np.arange(b,b+blocksize[i])
            output[dx] =1    
            
        # plt.plot(vel)
        # plt.plot(still*20,color='r')
        # plt.plot(output*15,color='g')
        return output
    
    
    @staticmethod
    def find_blocks(x,mergeblocks=False,merg_threshold = 5):
        x = np.append(x,0)
        x = np.append(0,x)
        dx =np.diff(x)
        bst = np.where(dx==1)[0]
        bed = np.where(dx==-1)[0]
        blocksize = bed-bst
        
        blockstart = bst
        if mergeblocks: # Merges blocks with small separations
            blockstart2 = blockstart+blocksize
            bdist = blockstart[1:]-blockstart2[:-1]
            bmergers = np.where(bdist<merg_threshold)[0]
            blockstart3 = np.delete(blockstart,bmergers+1)
            blocksize2 = np.zeros_like(blockstart3)
            for ib,b in enumerate(blockstart3):
               
                if ib<len(blockstart3)-1:
                    ibdx = np.where(blockstart==b)[0][0]
                    nbdx = np.where(blockstart==blockstart3[ib+1])[0][0]
                    blocksize2[ib] = blockstart[nbdx-1]+blocksize[nbdx-1]-blockstart[ibdx]
                else:
                    blocksize2[-1] = blocksize[-1]
            
            
            # blocksize[bmergers] = blocksize[bmergers]+blocksize[bmergers+1] 
            # blocksize = np.delete(blocksize,bmergers+1)
            # blockstart = np.delete(blockstart,bmergers+1)
            
            blockstart = blockstart3
            blocksize = blocksize2
        
        return blockstart, blocksize
    def find_nearest(search,x):
        df = search-x
        i = np.argmin(np.abs(df))
        
        return i
    
    def block2array(blocks,blocksize,arraysize):
        x = np.zeros(arraysize)
        
        bdx = np.concatenate([np.arange(b, b + blocksize[i]) for i, b in enumerate(blocks)])
        x[bdx] = 1
        return x
        
        # converts blocks into an array of ones and zeros. Useful when you are using block structure to clean up binary arrays
    
    
    def find_nearest_block(search,x):
        #x is array to query, search is array that you are finding indexes for
        I = np.zeros(len(search),dtype=int)
        for i,s in enumerate(search):
            df = s-x
            
            I[i] = np.argmin(np.abs(df))
        return I
    @staticmethod 
    def find_nearest_euc(search,x):
        df = search-x
        df = np.sum(df**2,axis=1)
        i = np.argmin(np.abs(df))
        
        return i
    def save_pick(data,savename):
        

        with open(savename, 'wb') as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    def load_pick(savename):
        with open(savename, 'rb') as handle:
            data = pickle.load(handle)
            
        return data
    
    def fictrac_repair(x,y):
        dx = np.abs(np.diff(x))
        dy = np.abs(np.diff(y))
        lrgx = dx>5 
        lrgy = dy>5 
        bth = np.logical_or(lrgx, lrgy)
        
        fixdx =[i+1 for i,b in enumerate(bth) if b]
        for i,f in enumerate(fixdx):
            
            x[f:] =x[f:]- (x[f]-x[f-1])
            
            y[f:] = y[f:]- (y[f]-y[f-1])
        return x, y

    def get_ft_time(df):
        t = pd.Series.to_numpy(df['timestamp'])
        t = np.array(t,dtype='str')
        t_real = np.empty(len(t),dtype=float)
        for i,it in enumerate(t):
            tspl = it.split('T')
            tspl2 = tspl[1].split(':')
            t_real[i] = float(tspl2[0])*3600+float(tspl2[1])*60+float(tspl2[2])
        t_real = t_real-t_real[0]
        return t_real
    
    def time_varying_correlation(x,y,window):
        """ 
        Function gets the time varying correlation between two signals, measured
        over a window specified
        """
        
        iter = len(x)-window
        output = np.zeros(len(x))
        for i in range(iter):
            idx = np.arange(i,i+window)
            cor = np.corrcoef(x[idx],y[idx])
            
            output[i+window] = cor[0,1] 
        return output
    
    def fictrac_repair_self(self,x,y):
        dx = np.abs(np.diff(x))
        dy = np.abs(np.diff(y))
        lrgx = dx>5 
        lrgy = dy>5 
        bth = np.logical_or(lrgx, lrgy)
        
        fixdx =[i+1 for i,b in enumerate(bth) if b]
        for i,f in enumerate(fixdx):
            
            x[f:] =x[f:]- (x[f]-x[f-1])
            
            y[f:] = y[f:]- (y[f]-y[f-1])
        return x, y
    
    def get_velocity(self,x,y,t):
        x,y = self.fictrac_repair_self(x.copy(),y.copy())
        dt = np.mean(np.diff(t))
        dx = np.diff(x)
        dy = np.diff(y)
        d_dist = np.sqrt(dx**2+dy**2)
        return dx/dt,dy/dt,d_dist/dt
    def get_ang_velocity(heading,t):
        heading = np.unwrap(heading)
        dt = np.mean(np.diff(t))
        dh = np.diff(heading)
        return dh/dt
    def phase_nulling(wedges,phase):
        pstandard = np.round(8*phase/np.pi).astype('int')
        rot_wedges = np.zeros_like(wedges)
        for i,o in enumerate(pstandard):
            
            tw = wedges[i,:]
            rot_wedges[i,:] = np.append(tw[o:],tw[:o])
        return rot_wedges
    def motor2heading(motor):
        motor = motor-800000
        mh =2*np.pi*np.mod(motor,800)/800
        heading = -np.arctan2(np.sin(mh),np.cos(mh))
        return heading
    def get_pvas(wedges):
        angles = np.linspace(-np.pi,np.pi,wedges.shape[1])
        weds = np.mean(wedges*np.sin(angles),axis=1)
        wedc = np.mean(wedges*np.cos(angles),axis=1)
        pva  = np.sqrt(weds**2+wedc**2)
        # p0 = np.mean(pva[pva<np.percentile(pva,10)])
        # pva = (pva-p0)/p0

        # pva_norm - measure of coherence

        # wednorm = wedges
        # wedmxmn = np.max(wednorm,axis=1)-np.min(wednorm,axis=1)
        # wednorm = wednorm/np.max(wednorm,axis=1)[:,np.newaxis]
        
        # weds = np.mean(wednorm*np.sin(angles),axis=1)
        # wedc = np.mean(wednorm*np.cos(angles),axis=1)
        # pva_norm  = np.sqrt(weds**2+wedc**2)
        return pva
    def phase_from_wed(wedges):
        angles = np.linspace(-np.pi,np.pi,wedges.shape[1])
        #angles = np.arange(wedges.shape[1]) * 2.0 * np.pi / wedges.shape[1] - np.pi + np.pi/16.
        weds = np.mean(wedges*np.sin(angles),axis=1)
        wedc = np.mean(wedges*np.cos(angles),axis=1)
        wedan = np.arctan2(weds,wedc)
        #pva  = np.sqrt(weds**2+wedc**2)
        
        return wedan
    def exp_phase_from_wed(wedges):
        wedges = np.exp(wedges)
        angles = np.linspace(-np.pi,np.pi,wedges.shape[1])
        weds = np.mean(wedges*np.sin(angles),axis=1)
        wedc = np.mean(wedges*np.cos(angles),axis=1)
        wedan = np.arctan2(weds,wedc)
        #pva  = np.sqrt(weds**2+wedc**2)
        
        return wedan
    def r2(y,ypred):
        ymu = np.mean(y)
        r2 =  1- (np.sum((y-ypred)**2)/(np.sum(y-ymu)**2))
        return r2
    def get_pva_shuffle(wedges,shuffnum=500):
        # Ouputs pvamp, pvangle, pvamp percentile
        wedges = wedges/np.max(wedges,axis=1)[:,np.newaxis]
        angles = np.linspace(-np.pi,np.pi,wedges.shape[1])
        sin_a = np.sin(angles)
        cos_a = np.cos(angles)
        
        
        weds = np.mean(wedges*sin_a,axis=1)
        wedc = np.mean(wedges*cos_a,axis=1)
        pvangle = np.arctan2(weds,wedc)
        pvamp  = np.sqrt(weds**2+wedc**2)
        # Shuffle
        T,N = wedges.shape
        idx = np.random.rand(shuffnum, T, N).argsort(axis=2)
        wedges_shuff = np.take_along_axis(wedges[None, :, :], idx, axis=2)
    
        # Compute shuffled PVAs
        weds_shuff = np.mean(wedges_shuff * sin_a, axis=2)
        wedc_shuff = np.mean(wedges_shuff * cos_a, axis=2)
        pvamp_shuff = np.sqrt(weds_shuff**2 + wedc_shuff**2)
        
        return pvamp,pvamp_shuff
        
    def complex_pca(X):
        #Function does pca with complex numbers this is useful for dimensionality reduction with rotational variables
        
        #It is essentially normal pca without any bells and whistles
        
        #Below written by chatgpt
        
        # Center the complex data
        X_centered = X - np.mean(X, axis=0)
        
        # Compute covariance (Hermitian)
        cov_matrix = np.dot(X_centered.conj().T, X_centered) / (X_centered.shape[0] - 1)
        
        # Eigen decomposition
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)
        
        # Sort eigenvalues and eigenvectors
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        
        # Project data onto principal components
        X_pca = np.dot(X_centered, eigvecs)
        return eigvals,eigvecs, X_pca
    def circular_xcorr_lags(theta1, theta2, max_lag=None):
        z1 = np.exp(1j * theta1)
        z2 = np.exp(1j * theta2)
        n = len(theta1)
        if max_lag is None:
            max_lag = n - 1
        lags = np.arange(-max_lag, max_lag + 1)
        corr = np.zeros(len(lags), dtype=complex)
        for i, lag in enumerate(lags):
            if lag < 0:
                corr[i] = np.mean(z1[:lag] * np.conj(z2[-lag:]))
            elif lag > 0:
                corr[i] = np.mean(z1[lag:] * np.conj(z2[:-lag]))
            else:
                corr[i] = np.mean(z1 * np.conj(z2))
        return lags, corr
    def circ_interp(x,xp,fp):
        fp_lin = fc.unwrap(fp)
        linterp = np.interp(x,xp,fp_lin)
        output = fc.wrap(linterp)
        return output
    
    def rowwise_cov(A,B):
        A_m = A-np.mean(A,axis=1)[:,np.newaxis]
        B_m = B- np.mean(B,axis=1)[:,np.newaxis]
        cov = np.mean(A_m*B_m,axis=1)
        return cov
    
    def rowwise_cov_smth(A,B,bins,centered=True):
        cov_out = np.zeros(len(A))
        A_new= A.copy()
        B_new = B.copy()
        A_new = A_new[:-bins,:]
        B_new = B_new[:-bins,:]
        for b in range(bins):
            A_new = np.append(A_new,A[b:-bins+b,:],axis=1)
            B_new = np.append(B_new,B[b:-bins+b,:],axis=1)
        
        A = np.asarray(A_new)
        B = np.asarray(B_new)
        
        A_m = A-np.mean(A,axis=1)[:,np.newaxis]
        B_m = B- np.mean(B,axis=1)[:,np.newaxis]
        cov = np.mean(A_m*B_m,axis=1)
        if centered:
            mid = int(bins/2)
            mend = bins-mid
            cov_out[mid:-mend] = cov
            return cov_out
        else:
            return cov
    def rowwise_pearson(A, B):
        A = np.asarray(A)
        B = np.asarray(B)
    
        # subtract row means
        A_centered = A - A.mean(axis=1, keepdims=True)
        B_centered = B - B.mean(axis=1, keepdims=True)
    
        # numerator
        numerator = np.sum(A_centered * B_centered, axis=1)
    
        # denominator
        denom = np.sqrt(np.sum(A_centered**2, axis=1) *
                        np.sum(B_centered**2, axis=1))
    
        return numerator / denom
    
    def rowwise_pearson_smth(A,B,bins):
        #Does rowwise pearson over multiple timebins
        A_new= A.copy()
        B_new = B.copy()
        A_new = A_new[:-bins,:]
        B_new = B_new[:-bins,:]
        for b in range(bins):
            A_new = np.append(A_new,A[b:-bins+b,:],axis=1)
            B_new = np.append(B_new,B[b:-bins+b,:],axis=1)
            
        A = np.asarray(A_new)
        B = np.asarray(B_new)
    
        # subtract row means
        A_centered = A - A.mean(axis=1, keepdims=True)
        B_centered = B - B.mean(axis=1, keepdims=True)
    
        # numerator
        numerator = np.sum(A_centered * B_centered, axis=1)
    
        # denominator
        denom = np.sqrt(np.sum(A_centered**2, axis=1) *
                        np.sum(B_centered**2, axis=1))
    
        return numerator / denom
    
    def rowwise_multivariate(X,y):
        Xt = np.transpose(X, (0, 2, 1))              
        XtX = Xt @ X                                  

        
        Xty = Xt @ y[..., None]                      

        
        beta = np.linalg.solve(XtX, Xty)     
        beta = beta.squeeze(-1)
        # Predictions
        y_hat = (X @ beta[..., None]).squeeze(-1) # (N, 16)
    
        # Residual sum of squares
        ss_res = np.sum((y - y_hat)**2, axis=1)   # (N,)
    
        # Total sum of squares
        y_mean = np.mean(y, axis=1, keepdims=True)
        ss_tot = np.sum((y - y_mean)**2, axis=1)
    
        # R^2 (handle constant y edge case)
        r2 = 1 - ss_res / ss_tot
        r2 = np.where(ss_tot == 0, np.nan, r2)
        

        return beta ,r2 ,y_hat

    def sliding_von_mises(x,winbef,winaf,kappa=None):
        dlen = len(x)-winbef
        means = np.array([stats.circmean(x[i:i+winbef] ,low=-np.pi,high=np.pi)for i in range(dlen)])
        
        if kappa is None:
            Rs = np.array([np.abs(np.mean(np.exp(1j*x[i:i+winbef]))) for i in range(dlen)])
            kappas = 1.0/(2.0* (1.0-Rs))
        else:
            Rs = np.array([np.abs(np.mean(np.exp(1j*x[i:i+winbef]))) for i in range(dlen)])
            kappas = 1.0/(2.0* (1.0-Rs))
            kappas = np.minimum(kappas,kappa)
            #kappas = np.ones_like(means)+kappa
        xmnsub = np.angle(np.exp(1j*x[winbef:] -1j* means)  )
        print(np.max(xmnsub))
        densities = np.array([np.mean(np.abs(stats.vonmises.cdf(xmnsub[i:i+winaf],kappas[i])-.5)) for i in range(dlen-winaf)])
        return densities,kappas
    def batch_nnls_with_r2(X, y):
        from scipy.optimize import nnls
        N = X.shape[0]
        nvar = X.shape[2]
        beta = np.zeros((N, nvar))
        r2 = np.zeros(N)
    
        for i in range(N):
            b, _ = nnls(X[i], y[i])
            beta[i] = b
    
            y_hat = X[i] @ b
            ss_res = np.sum((y[i] - y_hat)**2)
            ss_tot = np.sum((y[i] - y[i].mean())**2)
            r2[i] = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    
        return beta, r2        


    def batch_nnls_ridge(X, y, lam=1e-3):
        from scipy.optimize import nnls
    
        N, T, D = X.shape
        beta = np.zeros((N, D))
        r2 = np.zeros(N)
    
        sqrt_lam = np.sqrt(lam)
    
        for i in range(N):
            X_aug = np.vstack([X[i], sqrt_lam * np.eye(D)])
            y_aug = np.concatenate([y[i], np.zeros(D)])
    
            b, _ = nnls(X_aug, y_aug)
            beta[i] = b
    
            y_hat = X[i] @ b
            ss_res = np.sum((y[i] - y_hat)**2)
            ss_tot = np.sum((y[i] - y[i].mean())**2)
            r2[i] = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    
        return beta, r2

    def batch_ridge_with_r2(X, y, lam=1e-3, fit_intercept=False):
        """
        X: shape (N, 16, 2)
        y: shape (N, 16)
        lam: L2 regularization strength
    
        Returns:
            beta: shape (N, 2)   (or (N, 3) if intercept added)
            r2:   shape (N,)
        """
    
        N, T, D = X.shape  # T=16, D=2
    
        if fit_intercept:
            ones = np.ones((N, T, 1))
            X = np.concatenate([X, ones], axis=2)
            D += 1
    
        # Transpose
        Xt = np.transpose(X, (0, 2, 1))           # (N, D, T)
    
        # Normal equation components
        XtX = Xt @ X                               # (N, D, D)
    
        # Add λI (do not regularize intercept)
        I = np.eye(D)[None, :, :]                  # (1, D, D)
        if fit_intercept:
            I[:, -1, -1] = 0                       # no penalty on intercept
    
        XtX_reg = XtX + lam * I
    
        Xty = Xt @ y[..., None]                    # (N, D, 1)
    
        # Solve
        beta = np.linalg.solve(XtX_reg, Xty).squeeze(-1)  # (N, D)
    
        # Predictions
        y_hat = (X @ beta[..., None]).squeeze(-1)  # (N, T)
    
        # R²
        ss_res = np.sum((y - y_hat)**2, axis=1)
        y_mean = np.mean(y, axis=1, keepdims=True)
        ss_tot = np.sum((y - y_mean)**2, axis=1)
    
        r2 = 1 - ss_res / ss_tot
        r2 = np.where(ss_tot == 0, np.nan, r2)
    
        return beta, r2
    def time_varying_circ_corr(a,b,window):
        
        step = 1
        n = len(a)
        starts = range(0,n-window+1,step)
        center = True
        indices=[]
        correlations = []
        for start in starts:
            end = start+window
            r,_ = circ_corrcc(a[start:end],b[start:end])
            idx = (start + end - 1) / 2 if center else end - 1
            indices.append(idx)
            correlations.append(r)
 
        return np.array(indices), np.array(correlations)


    def wsumphase(phase, pva, winlength, decay_rate=None):
        """
        Compute a weighted circular mean of phase over a sliding window.

        Parameters
        ----------
        phase      : array_like, shape (N,)
                     Phase values in radians.
        pva        : array_like, shape (N,)
                     Weight values (e.g. phase-value amplitude).
        winlength  : int
                     Number of samples in the trailing window (inclusive of
                     the current sample).
        decay_rate : float or None
                     If given, apply exponential decay so that sample lag k
                     receives an additional multiplier of exp(-decay_rate * k).
                     k=0 is the current (most-recent) sample.
                     Larger values down-weight older samples more strongly.
                     If None (default), no decay is applied.

        Returns
        -------
        outphase : ndarray, shape (N,)
                   Weighted circular mean phase at each time point,
                   in radians (range [-π, π]).
        """
        phase = np.asarray(phase, dtype=float)
        pva   = np.asarray(pva,   dtype=float)
        N     = len(phase)

        # Pre-compute unit-vector components
        sin_phase = np.sin(phase)
        cos_phase = np.cos(phase)

        # Build the decay kernel (length = winlength, index 0 = most recent)
        lags = np.arange(winlength, dtype=float)          # 0, 1, …, winlength-1
        if decay_rate is not None:
            decay = np.exp(-decay_rate * lags)            # shape (winlength,)
        else:
            decay = np.ones(winlength)

        outphase = np.zeros(N)

        for t in range(N):
            # Indices of the window: from max(0, t-winlength+1) to t (inclusive)
            start = max(0, t - winlength + 1)
            idx   = np.arange(start, t + 1)              # ascending time order

            # Lag of each index relative to current sample t
            lag_idx = t - idx                             # 0 for idx==t (most recent)

            w = pva[idx] * decay[lag_idx]                # combined weights

            # Weighted circular mean via vector resultant
            S = np.sum(w * sin_phase[idx])
            C = np.sum(w * cos_phase[idx])

            outphase[t] = np.arctan2(S, C)

        return outphase
    
    
    def circular_column_interp(data, x_old, x_new):
        """
        Periodic interpolation across columns.
    
        Parameters
        ----------
        data : (n_rows, n_cols)
        x_old : original sample positions
        x_new : desired sample positions
    
        Returns
        -------
        interpolated array
        """
    
        period = x_old[-1] - x_old[0] + (x_old[1] - x_old[0])
    
        # Extend coordinates
        x_ext = np.concatenate([
            x_old - period,
            x_old,
            x_old + period
        ])
    
        # Extend data along columns
        data_ext = np.concatenate([data, data, data], axis=1)

        return np.apply_along_axis(
            lambda row: np.interp(x_new, x_ext, row),
            1,
            data_ext
        )

    def circular_interp_rows(data, x_old, x_new):
        """
        Interpolate circular data row-wise.
    
        Parameters
        ----------
        data : array (n_rows, n_points)
            Circular values in radians.
        x_old : array
            Original x positions.
        x_new : array
            New x positions.
    
        Returns
        -------
        out : array (n_rows, len(x_new))
            Interpolated circular data.
        """
    
        # Convert angles to complex unit circle
        z = np.exp(1j * data)
    
        # Interpolate real and imaginary parts separately
        real_interp = np.apply_along_axis(
            lambda row: np.interp(x_new, x_old, row),
            1,
            z.real
        )
    
        imag_interp = np.apply_along_axis(
            lambda row: np.interp(x_new, x_old, row),
            1,
            z.imag
        )
    
        # Convert back to angles
        return np.angle(real_interp + 1j * imag_interp)
    
    
    def kalman_filter_1d(r, process_var=1e-5, measurement_var=1e-2):
        """
        Simple 1D Kalman filter.
    
        Parameters
        ----------
        r : array-like
            Noisy measurements
        process_var : float
            Process variance (Q)
            Higher values = filter follows changes faster
        measurement_var : float
            Measurement variance (R)
            Higher values = stronger smoothing
    
        Returns
        -------
        xhat : ndarray
            Filtered signal
        """
    
        r = np.asarray(r)
    
        n = len(r)
    
        # Allocate arrays
        xhat = np.zeros(n)      # posterior estimate
        P = np.zeros(n)         # posterior error estimate
    
        xhat_minus = np.zeros(n)  # prior estimate
        P_minus = np.zeros(n)     # prior error estimate
    
        K = np.zeros(n)         # Kalman gain
    
        # Initial guesses
        xhat[0] = r[0]
        P[0] = 1.0
    
        for k in range(1, n):
    
            # Prediction step
            xhat_minus[k] = xhat[k-1]
            P_minus[k] = P[k-1] + process_var
    
            # Update step
            K[k] = P_minus[k] / (P_minus[k] + measurement_var)
    
            xhat[k] = xhat_minus[k] + K[k] * (r[k] - xhat_minus[k])
    
            P[k] = (1 - K[k]) * P_minus[k]
    
        return xhat

    def bump_suspend_straigten(self,ft2,ft):
        x = ft2['ft_posx'].to_numpy()
        y = ft2['ft_posy'].to_numpy()
        heading = ft2['ft_heading'].to_numpy()
        bumpo = ft['bump'].to_numpy()
        ubumps = bumpo[np.abs(bumpo)>0]
    
    
        #x = ft2['ft_posx'].to_numpy()
        #y = ft2['ft_posy'].to_numpy()
    
        #x,y = self.fictrac_repair(x,y)
        th = ft2['train_heading'].to_numpy()
        fh = ft2['fix_heading'].to_numpy()
        fh = fh.copy()
        bp = ft2['bump'].to_numpy()
        ins = ft2['instrip'].to_numpy()
        #heading = ft2['ft_heading'].to_numpy()
    
        add_array = np.zeros(len(th))
        fh[fh>0] = 1
        fh[np.isnan(fh.astype(float))] = 0
        dfh = np.where(np.diff(fh)>0)[0]
        print(ubumps)
        print(dfh)
        add_array[dfh] =ubumps
        add_array = np.cumsum(add_array)
    
        new_heading = self.circ_subtract(heading,-add_array)
        bstart,bsize =self.find_blocks(add_array>0)
        # rotate heading
        xnew = x.copy()
        ynew = y.copy()
        for i,b in enumerate(bstart):
            #plt.figure()
            theta = add_array[b+1]
            dx = np.arange(b,b+bsize[i],dtype=int)
            tx = xnew[dx]
            ty = ynew[dx]
            tx0 = tx-tx[0]
            ty0 = ty-ty[0]
    
            xy = np.append(tx0[:,np.newaxis],ty0[:,np.newaxis],axis=1)
            #plt.plot(xy[:,0],xy[:,1],color='k')
            rotmat = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            xy = np.matmul(xy,rotmat)
            #plt.plot(xy[:,0],xy[:,1],color='r')
            xn = xy[:,0]+tx[0]
            yn = xy[:,1]+ty[0]
            xnew[dx] = xn
            ynew[dx] = yn
            xnew[dx[-1]+1:] = xnew[dx[-1]+1:]-(xnew[dx[-1]+1]-xnew[dx[-1]])
            ynew[dx[-1]+1:] = ynew[dx[-1]+1:]-(ynew[dx[-1]+1]-ynew[dx[-1]])

        return xnew,ynew,new_heading
    def get_entries_exits(self,df,tt,ent_duration=0.5,odour='ACV'):
        if odour =='ACV':
            ins = df['instrip'].to_numpy()
        elif odour=='Oct':
            ins = df['mfc3_stpt'].to_numpy()>0
        elif odour =='universal':
            od = df['mfc1_stpt'].to_numpy()
            odmod = stats.mode(od)[0]
            ins = od<odmod
            
        
        
        td = np.mean(np.diff(tt))
        block,blocksize = self.find_blocks(ins)
        
        block_o = block.copy()
        thresh = np.round(ent_duration/td).astype(int)
        bdx = blocksize>=thresh
        block = block[bdx]
        blocksize = blocksize[bdx]-1
        e_ex = np.zeros((len(block),3),dtype='int')
        print(block.shape)
        for i,b in enumerate(block):
            e_ex[i,0] = b
            e_ex[i,1] = b+blocksize[i]
            try:
                next_block = np.min(block_o[block_o>b])
                e_ex[i,2] = next_block
            except:
                e_ex[i,2] = 0
        if e_ex[-1,2]==0: # if animal does not return to plume put in last measured timepoint
            e_ex[-1,2] = len(tt)-1
            
        if e_ex[-1,1]==e_ex[-1,2]:
            e_ex = e_ex[:-1,:] # clip off if ends in plume
        return e_ex
#         function [blockstart, blocksize] = findblocks(data,condition,val)
# % function takes array of ones and zeros and finds instances where there
# % is a contiguous block and returns the start and size
# % CD 03/03/2020
# if size(data,2)>size(data,1)
#     data = data';
# end
# if sum(abs(data)>1)>0
#     error('Function only takes vectors of ones and zeros')
# end
# data = [0;data;0]; %pad data to find edges
# df = diff(data);
# if sum(abs(df))==0
#     blockstart = [];
#     blocksize = [];
#     return
# end
# bst = find(df==1);
# bed = find(df==-1);
# blocksize = bed-bst;
# blockstart = bst;
# [blocksize,i] = sort(blocksize,'descend');
# blockstart = blockstart(i);
# if nargin>1
#     switch condition
#         case 'runorder'
#             [blockstart,i] = sort(blockstart,'ascend');
#             blocksize = blocksize(i);
#         case 'max'
#             blockstart = blockstart(1);
#             blocksize = blocksize(1);
#         case 'first'
#             [blockstart,i] = min(blockstart);
#             blocksize = blocksize(i);
#         case 'minsize'
#             [blockstart,i] = sort(blockstart,'ascend');
#             blocksize = blocksize(i);
#             blockstart = blockstart(blocksize>=val);
#             blocksize = blocksize(blocksize>=val);
#         case 'maxsize'
#             [blockstart,i] = sort(blockstart,'ascend');
#             blocksize = blocksize(i);
#             blockstart = blockstart(blocksize<=val);
#             blocksize = blocksize(blocksize<=val);
#     end
# end
# end