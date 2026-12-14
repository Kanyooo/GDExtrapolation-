#!/usr/bin/env python3
"""Scalar threshold, using the stable digamma representation of the finite sum."""
import argparse, json
import mpmath as mp

def harmonic_sum(N,a):
    T=N+a+1;s=mp.sqrt(T*T+1)
    rho=(1+1/(s+T))/2
    return T/(2*s)*(mp.digamma(N+rho)-mp.digamma(rho)
        +mp.digamma(N+a+rho+1)-mp.digamma(a+rho+1))

def critical_alpha(N,dps=50):
    mp.mp.dps=dps
    N=int(N)
    if N<1:raise ValueError("N must be a positive integer")
    lo=mp.mpf(0);hi=mp.mpf(1)
    for _ in range(4*dps):
        mid=(lo+hi)/2
        A=mid**2+mid*(mid+1)**2/N
        if A*harmonic_sum(N,mid)>1:hi=mid
        else:lo=mid
    return (lo+hi)/2

def main():
    p=argparse.ArgumentParser();p.add_argument('N',type=int,nargs='*',default=[1,2,5,10,20,40,80,160,320,10000,1000000]);args=p.parse_args()
    for N in args.N:
        a=critical_alpha(N)
        print(json.dumps({'N':N,'alpha':mp.nstr(a,30),'c_minus_one':mp.nstr(a/N,30),
           'scaled_alpha':mp.nstr(a*mp.sqrt(mp.log(N)),30)}))

if __name__=='__main__':main()
