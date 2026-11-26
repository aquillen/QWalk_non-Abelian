# helper subroutines for non-Abelian discrete quantum walks

import numpy as np

import matplotlib.pyplot as plt
import scipy

# import qutip as qutip
# not currently used

from numpy import linalg as LA


# check to see if an np.array square matrix is unitary 
# to call this with a qutip object A, pass A.full()
# arguments:
#  m:  a square matrix
# returns:
#  boolean True/False
def is_unitary(m):
    bb = np.allclose(np.eye(len(m)), m.dot(m.T.conj()), rtol=1e-05, atol=1e-08) # for square numpy array m
    return bb  # returns boolean

# plot routine to show real and complex components of a matrix
# arguments:
#   matrix:  square matrix complex
#   vmin,mvax: display range for imshow
#   ofile: if you want an output png file
# calls: plt_boxes()
def pltRI(matrix,vmin=-1,vmax=1,ofile='',clabel0='',clabel1='',ReIm=True,\
        dims=[],ndims=[]):
    fig,axarr = plt.subplots(1,2,figsize=(4,2),dpi=150)
    plt.subplots_adjust(wspace=0,hspace=0)
    ax0 = axarr[0]
    ax1 = axarr[1]
    ax1.set_yticks([])
    orstring = 'upper'  # 0,0 on top left ,
    im0 = ax0.imshow(np.real(matrix),origin=orstring,vmin=vmin,vmax=vmax,cmap='bwr')
    im1 = ax1.imshow(np.imag(matrix),origin=orstring,vmin=vmin,vmax=vmax,cmap='bwr')
    plt.colorbar(im1,ax=axarr[:],shrink=0.7)
    if (len(clabel0)>2):
        ax0.text(0.01,1.03,clabel0, transform=ax0.transAxes)
    if (len(clabel1)>2):
        ax1.text(0.01,1.03,clabel1, transform=ax1.transAxes)
    if (ReIm==True):
        ax0.text(0.012,0.015,'Re', fontsize=10,transform=ax0.transAxes)
        ax1.text(0.012,0.015,'Im', fontsize=10,transform=ax1.transAxes)
    if (len(dims)>1):
        plt_boxes(ax0,dims,color='navy',lw=0.5)
        plt_boxes(ax1,dims,color='navy',lw=0.5)
    if (len(ndims)>1):
        plt_boxes(ax0,ndims,color='green',lw=1.3)
        plt_boxes(ax1,ndims,color='green',lw=1.3)
    if (len(ofile)> 3):
        plt.savefig(ofile)
    plt.show()
    
# create block sizes for d_lam
def dlams(dims):
    dlist = []
    for k in range(len(dims)):
        dlam = int(dims[k])
        for m in range(dlam):
            dlist = np.append(dlist,dlam)
    return dlist
        
    
from matplotlib.patches import Rectangle
# assume that dims is a array containing a list of d_lambda^2
def plt_boxes(ax,dims,color='navy',lw=1):
    n = np.sum(dims)
    nstart = np.cumsum(dims)
    #print(nstart)
    istart = -0.5 # first identity irrep
    rect = Rectangle((istart,istart),dims[0],dims[0],\
                fc='none',ec=color,linewidth=lw)
    ax.add_patch(rect)
    for k in range(1,len(dims)):

        istart = int(nstart[k-1]) - 0.5
        width = dims[k]
        rect = Rectangle((istart,istart),width,width,\
                fc='none',ec=color,linewidth=lw)
        ax.add_patch(rect)
        
    
# assemple the superoperator from index recipe using a list of shift operators (in fourier basis)
# shift_arr should be a tuple of permutation operators, one for each graph edge
# returns superop in full coin x vertex space
# also returns a superop with coin space traced out
# indexing nightmare
def compute_superop(shift_arr,test_index=False):
    nc = len(shift_arr)  # get the dimension of the coin space from the length of the list
    shift_j = shift_arr[0]
    nv = shift_j.shape[0]  # get the dimension of the group from the dimension of the permutation operators
    E_sup = np.zeros((nc,nv,nv,nc,nv,nv),dtype=complex) # for storing the superop
    for j in range(0,nc):
        shift_j = shift_arr[j]
        for m in range(0,nv):
            for l in range(0,nv):
                for a in range(0,nc):
                    for c in range(0,nv):
                        for d in range(0,nv):
                            E_sup[j,m,l,a,c,d] = shift_j[m,c]*np.conj(shift_j[l,d])  # fill in the matrix
    E_sup /= nc
    # Now I need to reshape the matrix to get the superoperator so that we can try and find its eigenvalues
    
    E_sup_copy = np.copy(E_sup) # make a copy before we flatten in situe
    
    # flatten the matrix
    E_sup_new = np.reshape(E_sup, (nc*nv*nv, nc*nv*nv), order='C')
                # order could be 'F'?
    # with order C, the  last index changes fastest
    #   so this means we reshapped with l changing m chaning and then j?
    # with order F, the first index changes fastest
    
    # compute the traced in the coin space of the superoperator
    # we get another superop, but lower dimensional
    # I am not sure the trace is correct here as
    # the indexing |j><j| from |a><a|
    E_trA = np.zeros((nv,nv,nv,nv),dtype=complex)
    for m in range(0,nv):
        for l in range(0,nv):
            for c in range(0,nv):
                for d in range(0,nv):
                    for j in range(0,nc):
                        shift_j = shift_arr[j]
                        #E_trA[m,l,c,d] +=E_sup_copy[j,m,l,j,c,d]
                        E_trA[m,l,c,d] += shift_j[m,c]*np.conj(shift_j[l,d])
              
    if (test_index==True):
        E_trA[0,5,0,0] = -1j;     # vertical 5 down on left side
        E_trA[3,0,0,0] = -1j;    # 3*6 = 18, vertical, gain on left side
        E_trA[0,0,3,0] = 1j;      # horizontal is 3*6=18
        E_trA[0,0,0,4] = 1j;      # horixontal top 4
    E_trA /= nc
    # flatten the matrix
    E_trA_new = np.reshape(E_trA,(nv*nv,nv*nv),order='C')
        
    return E_sup_new,E_trA_new

# take a single complex number and zeros out
#  its real or complex parts if either of them are small
# returns a complex number
def zero_small(z,min_val=1e-14):
    zr = np.real(z)
    zi = np.imag(z)
    if (np.abs(np.imag(z)) <min_val):
        zi = 0.0
    if (np.abs(np.real(z)) <min_val):
        zr = 0.0
    new_z =  zr + 1j*zi
    return new_z
    
    
# remove small values from list of eigenvalues
# this changes the eigenvalue array list
# arguments:
#   eigenvalues: a 1d array of eigenvalues
def strip_small(eigenvalues,min_val=1e-14):
    #min_val = 1e-14
    for k in range(len(eigenvalues)):
        z = eigenvalues[k]
        zr = np.real(z)
        zi = np.imag(z)
        if (np.abs(np.imag(z)) <min_val):
            zi = 0.0
        if (np.abs(np.real(z)) <min_val):
            zr = 0.0
        z = zr + 1j*zi
        eigenvalues[k] = z
      
# same as strip_small except for 2d matrices
def strip_small_2darr(matrix,min_val=1e-14):
    na = matrix.shape[0]
    nb = matrix.shape[1]
    for j in range(na):
        for k in range(nb):
            z = matrix[j,k]
            zr = np.real(z)
            zi = np.imag(z)
            if (np.abs(np.imag(z)) <min_val):
                zi = 0.0
            if (np.abs(np.real(z)) <min_val):
                zr = 0.0
            z = zr + 1j*zi
            matrix[j,k] = z
            
# let's show the eigenvectors of superoperator with eigenvalues near 1, -1
# these are eigenvectors of the full superoperator and are flattened
# we first restore them to the shape nc x nv x nv, and then trace out the coin
# and then show the nv x nv matrices as images
# arguments:
#   shift_arr:  a tupple of permutation operators
#   eigenvalues:  list of eigenvalues of superop, there should be |S|*|G|^2 of them
#   eigenvectors: associated eigenvectors
# this routine takes the trace over the coin index of the eigenvectors
# calls pltRI() which shows real and complex parts as an image
def showevecs(shift_arr,eigenvalues,eigenvectors):
    #maxk = 11
    maxk = eigenvalues.shape[0]
    print(" ")
    nc = len(shift_arr)  # get the dimension of the coin space from the length of the list
    shift_j = shift_arr[0]
    nv = shift_j.shape[0]  # get the dimension of the group from the dimension of the permutation operators
    for k in range(0,maxk):
        lam = eigenvalues[k]
        if (np.abs(lam - 1) < 1e-5):  # eigenvalue near 1
            evec = np.reshape(eigenvectors[:,k], (nc,nv,nv))
            
            evec_tr = np.zeros((nv,nv),dtype=complex)   # for trace over coin index
            for j in range(nc):
                evec_tr += np.squeeze(evec[j,:,:])   # compute trace
                
            tr_value = np.trace(evec_tr)
            #print('tr {:.1f}'.format(np.trace(evec_tr)))
            if (np.abs(tr_value) > 0.1):
                evec_tr /= tr_value # normalize

            print('lam={:.1f} tr={:.1f}'.format(lam,np.trace(evec_tr)));
            pltRI(evec_tr,vmin=-0.5,vmax=0.5)  # show eigenvector nvxnv space


    print(" ")
    for k in range(0,maxk):
        lam = eigenvalues[k]
        if (np.abs(lam + 1) < 1e-5):  #eigenvalue near -1
            evec = np.reshape(eigenvectors[:,k], (nc,nv,nv))
            #print('{:.1f}'.format(lam));
            
            evec_tr = np.zeros((nv,nv),dtype=complex)
            for j in range(nc):
                evec_tr += np.squeeze(evec[j,:,:])  # compute trace over coin index

            tr_value = np.trace(evec_tr)
            #print('tr {:.1f}'.format(np.trace(evec_tr)))
            if (np.abs(tr_value) > 0.1):
                evec_tr /= tr_value # normalize to 1 if trace can be as large as 1
            print('lam={:.1f} tr={:.1f}'.format(lam,np.trace(evec_tr)));
            pltRI(evec_tr,vmin=-0.5,vmax=0.5)  # show eigenvector

    nm = 0 ; npos = 0 ; nextra = 0
    for k in range(0,maxk):
        lam = eigenvalues[k]
        if (np.abs(np.abs(lam) - 1) < 1e-5):  # eigenvalue has magnitude 1
            if   (np.abs(lam + 1) < 1e-5):  #eigenvalue near -1
                nm +=1
            elif (np.abs(lam - 1) < 1e-5):  # eigenvalue near 1
                npos +=1
            else:
                nextra += 1
    print('1:{:d} -1:{:d} phase:{:d}'.format(npos,nm,nextra))
    
# show nonzero eigenvectors of the superoperator restricted to the rho_B space
# calls pltRI() which shows real and complex parts as an image
# arguments:
#   eigenvalues: an array of eigenvalues
#   eigenvectors: an accompaying array of eigenvectors
def showevecsA(eigenvalues,eigenvectors,lam1=False):
    nne = len(eigenvalues)
    nv = int(np.sqrt(eigenvectors.shape[0]))
    for k in range(nne):
        lam = eigenvalues[k]
        if (np.abs(lam) > 1e-5):
            if (lam1 ==True) and (np.abs(np.abs(lam) - 1) <1e-5):
                evec = np.reshape(eigenvectors[:,k], (nv,nv))
                tr_value = np.trace(evec)
                print('lam = {:.1f}, tr = {:.1f}'.format(lam,tr_value))
                pltRI(evec,vmin=-0.5,vmax=0.5)

# print out the number of eigenvalues that are close to value val
# arguments:
#   eigenvalues: an array of eigenvalues
#   val: a real or complex number
def nevals(eigenvalues,val):
    n=0
    for k in range(len(eigenvalues)):
        lam = eigenvalues[k]
        if (np.abs(lam-val) < 1e-4):
            n+= 1
    print('lam={:.2f} n_lam={:d}'.format(val,n))

# compute the depolarization coin channel directly
# arguments:
#   rho :should have dimensions [nc,nv,nc,nv]
#   shift_arr: contains a tuple of permutation operators
# index rho as rho_{ac,bd} \ket{ac}\bra{bd}
# this routine is in whatever basis you give the permutation operators
# returns: cal E (rho) the depolarized coin quantum channel
#   cal E is an nc*nv x nc*nv square matrix
# calls: trace_A()
def calE(rho,shift_arr):
    nc = rho.shape[0]
    nv = rho.shape[1]
    rho_A = trace_A(rho)  # compute the trace
    rho_new = np.zeros((nc,nv,nc,nv),dtype =complex)
    
    for j in range(nc):
        pi_j = shift_arr[j]
        pi_j_dagger = pi_j.T.conj()
        prod = np.matmul(np.matmul(pi_j,rho_A),pi_j_dagger)   # pi_j rho_A pi_j^\dagger
        for m in range(nv):
            for n in range(nv):
                rho_new[j,m,j,n] = prod[m,n]
    rho_new /= nc
    return rho_new

# compute the trace over first index of a density operator
# arguments:  rho: is a |S|x |G| square matrix (nc x nv)
#     index rho as rho_{ac,bd} \ket{ac}\bra{bd}
# returns:  rho_B a nv x nv matrix
#     rho_B_cd = sum_a rho_ac,bd
def trace_A(rho):
    nc = rho.shape[0]
    nv = rho.shape[1]
    rho_b = np.zeros((nv,nv), dtype = complex)
    for a in range(nc):
        for c in range(nv):
            for d in range(nv):
                rho_b[c,d] += rho[a,c,a,d]
    return rho_b

# create a density operator in a larger space from rho_B
# arguments:
#   rho_B: is an |G|x|G| =(nvxnv) square density matrix
#   nc: is dimension of coin space or |S|
# returns: rho_big= 1/|S| sum_j=0^|S| |j><j| \otimes rho_B
#   rho_big has dimensions: [nc,nv,nc,nv]
def tens_tr(rho_B,nc):
    nv = rho_B.shape[0]
    rho_big = np.zeros((nc,nv,nc,nv),dtype = complex)
    for j in range(nc):
        for a in range(nv):
            for b in range(nv):
                rho_big[j,a,j,b] = rho_B[a,b]
    rho_big/= nc
    return rho_big
    
# given an |G|x|G| = nvxnv matrix rho_B compute the channel
# with coin traced out and for the vertex subspace alone
# arguments: rho_B nvxnv matrix
# shift_arr: set of permutation ops
# returns:
#    sum_j pi_j rho_b pi_j^\dagger /|S|
#    this result is nvxnv matrix
# basis is whatever basis that the permutation ops are in
def calE_B(rho_B,shift_arr):
    nc = len(shift_arr)
    rhoB_new = np.zeros((nv,nv),dtype =complex)
    for j in range(nc):
        pi_j = shift_arr[j]
        pi_j_dagger = pi_j.T.conj()
        prod = np.matmul(np.matmul(pi_j,rho_B),pi_j_dagger)   # pi_j rho_A pi_j^\dagger
        rhoB_new += prod
    rhoB_new/= nc
    return rhoB_new

