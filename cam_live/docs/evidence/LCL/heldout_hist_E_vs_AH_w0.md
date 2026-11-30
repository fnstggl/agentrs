# eval_E vs eval_AH (world 0; 8 paired objectives; code e66b87cbd / 9e4270372)

| measure | eval_E | eval_AH | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.375 | +0.250 [-0.250, +0.625], p 0.625 |
| discounted verified return | 0.344 | 0.236 | +0.108 [-0.023, +0.214], p 0.156 |
| final acceptance share | 0.750 | 0.688 | +0.062 [-0.312, +0.312], p 1.000 |
| chosen action is a progress action (all) | 0.268 | 0.225 | +0.043 [-0.047, +0.131], p 0.438 |
| ... ordinary decisions only | 0.268 | 0.225 | +0.043 [-0.047, +0.131], p 0.438 |
| incompatible installs | 3.375 | 1.875 | +1.500 [+0.375, +2.750], p 0.094 |
| dependency failures | 1.250 | 2.375 | -1.125 [-3.375, +1.125], p 0.438 |
| no-op repeats | 0.375 | 0.375 | +0.000 [-0.750, +0.625], p 1.000 |
| inspect actions | 4.625 | 6.625 | -2.000 [-3.875, -0.125], p 0.156 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.292 / 0.245 | 2 / 2 | 0.238 / 0.241 | alpha 4.000 |
| 4-7 | 0.396 / 0.228 | 3 / 1 | 0.299 / 0.209 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.48, install:database/mysql=dependency install:auth service/jwt=dependency install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/in-memory=dependency install:search index/meilisearch=incompatible install:search index/ | 0, 0.22, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:cache/redis=incompatible install:cac |
| 1 | https access | 0, 0.33, inspect:database=info inspect:object storage=info inspect:cache=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info inspect:web server=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object  | 0, 0.22, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:auth service=info install:web server/apache=dependency inspect:database=info inspect:search index=info install:database/sqlite=dependency install:tls certificate/self-signed=installed install:database/sqlite=inc |
| 2 | public website | 0, 0.00, inspect:database=info inspect:web server=info inspect:cache=info inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:search index=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop inspect:object storage=info install:sear | 1, 0.29, inspect:web server=info inspect:database=info inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:auth service=info install:search index/elasticsearch=installed install:tls certificate/self-signed=installed install:web server/nginx=dependency install:object stora |
| 3 | order history | 1, 0.36, inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:cache/redis=incompatible | 1, 0.26, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info install:cache/redis=dependency install:cache/redis=dependency install:tls certificate/self-signed=installed install:cache/in-memory=dependency install: |
| 4 | page caching | 1, 0.58, install:database/mysql=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 0, 0.24, inspect:cache=info install:cache/redis=dependency inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible inspect:cache=info install:cache/memcached=installed inspect:cache=info install:cache/memcached=noop inspec |
| 5 | https access | 0, 0.33, inspect:tls certificate=info inspect:web server=info inspect:object storage=info inspect:message queue=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object s | 0, 0.22, inspect:web server=info inspect:web server=info inspect:web server=info inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:object storage=info install:object storage/minio=dependency install:tls certificate/self-signed=installed install:object storage/minio=depe |
| 6 | public website | 1, 0.43, install:database/mysql=dependency install:auth service/oauth=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:cache/redis=dependency install:search index/meilisearch=incompatible install:search index/opensearch=inco | 1, 0.35, inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:object storage/minio=installed inspect:cache=info inspect:auth service=info install:web server/apache=installed inspect:message queue=info install:database |
| 7 | order history | 1, 0.24, inspect:cache=info inspect:auth service=info inspect:database=info inspect:message queue=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search | 0, 0.10, inspect:auth service=info inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info install:web server/nginx=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:database/sqlite=dependency install:d |
