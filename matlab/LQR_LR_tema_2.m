clear all

s=-3:0.01:3;
a=-3:0.01:1;

v=vpi(s);
q1=qpi(1,a);
q2=qpi(2,a);
%%

figure(1)
plot(s,v)
title('Função valor')
xlabel('s')

figure(2)
plot(a,q1)
title('Função Q (s=1)')
xlabel('a')

figure(3)
plot(a,q2)
title('Função Q (s=2)')
xlabel('a')

%%
function out=vpi(s)
    out=-(1.25/(1-0.324))*s.^2;
end


function out=qpi(s,a)
    out=-s^2-a.^2-0.9*(1.25/(1-0.324))*(1.1*s+a).^2;
end