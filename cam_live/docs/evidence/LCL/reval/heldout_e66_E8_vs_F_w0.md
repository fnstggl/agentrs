# eval_E8 vs eval_F (world 0; 8 paired objectives; code e66b87cbd / e66b87cbd)

| measure | eval_E8 | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.000 | +0.625 [+0.250, +0.875], p 0.062 |
| discounted verified return | 0.412 | 0.152 | +0.260 [+0.152, +0.362], p 0.008 |
| final acceptance share | 0.812 | 0.438 | +0.375 [+0.188, +0.500], p 0.031 |
| chosen action is a progress action (all) | 0.375 | 0.172 | +0.203 [+0.097, +0.330], p 0.016 |
| ... ordinary decisions only | 0.375 | 0.172 | +0.203 [+0.097, +0.330], p 0.016 |
| incompatible installs | 0.125 | 4.375 | -4.250 [-4.750, -3.750], p 0.008 |
| dependency failures | 3.125 | 0.500 | +2.625 [+1.250, +3.875], p 0.031 |
| no-op repeats | 0.500 | 0.125 | +0.375 [-0.250, +1.125], p 0.500 |
| inspect actions | 3.000 | 7.875 | -4.875 [-5.375, -4.375], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.447 / 0.152 | 3 / 0 | 0.375 / 0.172 | alpha 4.000 |
| 4-7 | 0.377 / 0.151 | 2 / 0 | 0.375 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.62, inspect:cache=info install:tls certificate/self-signed=installed install:cache/memcached=dependency install:search index/elasticsearch=installed install:cache/memcached=installed install:database/mysql=installed | 0, 0.17, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:database/sqlite=dependency install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible instal |
| 1 | https access | 1, 0.47, inspect:tls certificate=info inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:cache/memcached=dependency inspect:message queue=info install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency instal | 0, 0.19, inspect:web server=info inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:message queue=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elast |
| 2 | public website | 0, 0.17, inspect:search index=info install:auth service/ldap=dependency inspect:database=info install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:auth service/ldap=dependency install:auth service/ | 0, 0.11, install:auth service/oauth=dependency inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:message queue=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=in |
| 3 | order history | 1, 0.52, inspect:database=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed inspect:object storage=info inspect:message queue=info install:cache/memcached=dependency install:auth service/ldap=installed inspect:search index=info install:searc | 0, 0.13, inspect:auth service=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible inspect:message queue=info install:tls certificate |
| 4 | page caching | 1, 0.41, inspect:web server=info inspect:tls certificate=info install:cache/memcached=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:cache/memcached=dependency inspect:search index=info install:search index/elasticsearch=installed install:cache/memcached | 0, 0.19, inspect:cache=info inspect:tls certificate=info inspect:database=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:cache/redis=in |
| 5 | https access | 1, 0.73, inspect:search index=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:message queue/rabbitmq=installed | 0, 0.30, inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:search index=info inspect:database=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch |
| 6 | public website | 0, 0.24, inspect:cache=info inspect:database=info inspect:tls certificate=info install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:auth service/ldap=dependency install:database/mysql=installed install:auth service/ldap=installed install:auth service/ldap=noop install:ca | 0, 0.00, inspect:web server=info inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info inspect:cache=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-si |
| 7 | order history | 0, 0.13, inspect:database=info inspect:cache=info inspect:object storage=info inspect:tls certificate=info install:cache/memcached=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:ca | 0, 0.11, inspect:web server=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inspect:search index=info install:search index/opensearch=incompatible install:search i |
