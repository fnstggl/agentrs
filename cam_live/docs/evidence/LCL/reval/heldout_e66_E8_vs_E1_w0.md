# eval_E8 vs eval_E (world 0; 8 paired objectives; code e66b87cbd / e66b87cbd)

| measure | eval_E8 | eval_E | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.625 | +0.000 [-0.500, +0.500], p 1.000 |
| discounted verified return | 0.412 | 0.344 | +0.068 [-0.065, +0.205], p 0.406 |
| final acceptance share | 0.812 | 0.750 | +0.062 [-0.188, +0.312], p 1.000 |
| chosen action is a progress action (all) | 0.375 | 0.268 | +0.107 [-0.010, +0.246], p 0.219 |
| ... ordinary decisions only | 0.375 | 0.268 | +0.107 [-0.010, +0.246], p 0.219 |
| incompatible installs | 0.125 | 3.375 | -3.250 [-4.000, -2.375], p 0.008 |
| dependency failures | 3.125 | 1.250 | +1.875 [+0.125, +3.625], p 0.125 |
| no-op repeats | 0.500 | 0.375 | +0.125 [-0.500, +0.750], p 1.000 |
| inspect actions | 3.000 | 4.625 | -1.625 [-3.375, +0.250], p 0.172 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.447 / 0.292 | 3 / 2 | 0.375 / 0.238 | alpha 4.000 |
| 4-7 | 0.377 / 0.396 | 2 / 3 | 0.375 / 0.299 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.62, inspect:cache=info install:tls certificate/self-signed=installed install:cache/memcached=dependency install:search index/elasticsearch=installed install:cache/memcached=installed install:database/mysql=installed | 1, 0.48, install:database/mysql=dependency install:auth service/jwt=dependency install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/in-memory=dependency install:search index/meilisearch=incompatible install:search index/ |
| 1 | https access | 1, 0.47, inspect:tls certificate=info inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:cache/memcached=dependency inspect:message queue=info install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency instal | 0, 0.33, inspect:database=info inspect:object storage=info inspect:cache=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info inspect:web server=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object  |
| 2 | public website | 0, 0.17, inspect:search index=info install:auth service/ldap=dependency inspect:database=info install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:auth service/ldap=dependency install:auth service/ | 0, 0.00, inspect:database=info inspect:web server=info inspect:cache=info inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:search index=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop inspect:object storage=info install:sear |
| 3 | order history | 1, 0.52, inspect:database=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed inspect:object storage=info inspect:message queue=info install:cache/memcached=dependency install:auth service/ldap=installed inspect:search index=info install:searc | 1, 0.36, inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:cache/redis=incompatible |
| 4 | page caching | 1, 0.41, inspect:web server=info inspect:tls certificate=info install:cache/memcached=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:cache/memcached=dependency inspect:search index=info install:search index/elasticsearch=installed install:cache/memcached | 1, 0.58, install:database/mysql=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed |
| 5 | https access | 1, 0.73, inspect:search index=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:message queue/rabbitmq=installed | 0, 0.33, inspect:tls certificate=info inspect:web server=info inspect:object storage=info inspect:message queue=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object s |
| 6 | public website | 0, 0.24, inspect:cache=info inspect:database=info inspect:tls certificate=info install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:auth service/ldap=dependency install:database/mysql=installed install:auth service/ldap=installed install:auth service/ldap=noop install:ca | 1, 0.43, install:database/mysql=dependency install:auth service/oauth=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:cache/redis=dependency install:search index/meilisearch=incompatible install:search index/opensearch=inco |
| 7 | order history | 0, 0.13, inspect:database=info inspect:cache=info inspect:object storage=info inspect:tls certificate=info install:cache/memcached=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:tls certificate/self-signed=installed install:ca | 1, 0.24, inspect:cache=info inspect:auth service=info inspect:database=info inspect:message queue=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search |
