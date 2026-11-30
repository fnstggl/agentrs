# learn_L vs learn_NL (world 0; 8 paired objectives; code cc594b874 / cc594b874)

| measure | learn_L | learn_NL | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.750 | 0.125 | +0.625 [+0.250, +1.000], p 0.062 |
| discounted verified return | 0.376 | 0.173 | +0.203 [+0.104, +0.296], p 0.016 |
| final acceptance share | 0.875 | 0.500 | +0.375 [+0.188, +0.625], p 0.062 |
| chosen action is a progress action (all) | 0.297 | 0.172 | +0.126 [+0.073, +0.187], p 0.016 |
| ... ordinary decisions only | 0.245 | 0.176 | +0.070 [-0.060, +0.212], p 0.438 |
| ... experiments only | 0.427 | 0.160 | +0.268 [+0.109, +0.443], p 0.023 |
| incompatible installs | 2.125 | 3.625 | -1.500 [-3.250, +0.500], p 0.242 |
| dependency failures | 1.875 | 0.750 | +1.125 [+0.375, +1.875], p 0.078 |
| no-op repeats | 1.375 | 1.125 | +0.250 [-1.375, +1.750], p 0.875 |
| inspect actions | 3.375 | 7.250 | -3.875 [-5.000, -2.750], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.337 / 0.187 | 3 / 0 | 0.133 / 0.174 | alpha 0.567 |
| 4-7 | 0.415 / 0.158 | 3 / 1 | 0.358 / 0.178 | alpha 2.478 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | user login | 1, 0.41, inspect:auth service=info inspect:database=info inspect:search index=info install:database/sqlite=dependency inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database/postgres=inco | 0, 0.19, inspect:message queue=info inspect:database=info inspect:cache=info install:database/sqlite=dependency inspect:search index=info install:message queue/nats=dependency install:search index/meilisearch=incompatible install:search index/elasticsearch=installed inspect:tls certificate=info install:tls c |
| 1 | full-text search | 1, 0.48, inspect:auth service=info install:tls certificate/letsencrypt=incompatible inspect:search index=info install:search index/elasticsearch=installed install:search index/meilisearch=noop inspect:message queue=info inspect:web server=info install:search index/opensearch=noop install:search index/meilise | 0, 0.27, inspect:search index=info inspect:database=info inspect:auth service=info inspect:object storage=info inspect:cache=info inspect:message queue=info install:search index/elasticsearch=installed inspect:tls certificate=info inspect:web server=info install:search index/meilisearch=noop install:search i |
| 2 | file uploads | 0, 0.13, install:database/mysql=dependency inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:web server=info inspect:cache=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop install:database/mysql=installed install:cache/in-memo | 0, 0.11, inspect:database=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:search index=info inspect:auth service=info inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:search index/elasticsea |
| 3 | background jobs | 1, 0.33, install:database/mysql=dependency inspect:message queue=info install:search index/elasticsearch=installed inspect:auth service=info inspect:cache=info inspect:database=info install:object storage/minio=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install: | 0, 0.17, inspect:database=info inspect:web server=info inspect:search index=info inspect:cache=info inspect:object storage=info inspect:message queue=info inspect:auth service=info install:database/postgres=dependency install:tls certificate/letsencrypt=incompatible install:search index/elasticsearch=install |
| 4 | user login | 1, 0.70, inspect:auth service=info inspect:database=info install:tls certificate/self-signed=installed install:object storage/s3=dependency install:database/mysql=installed install:auth service/ldap=installed | 1, 0.28, inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:object storage=info inspect:cache=info inspect:auth service=info inspect:web server=info inspect:database=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible insta |
| 5 | full-text search | 1, 0.44, install:auth service/ldap=dependency install:auth service/ldap=dependency inspect:database=info install:tls certificate/self-signed=installed install:database/mysql=installed install:search index/elasticsearch=installed install:search index/elasticsearch=noop install:tls certificate/self-signed=noop | 0, 0.22, inspect:tls certificate=info inspect:auth service=info inspect:database=info inspect:cache=info inspect:web server=info inspect:search index=info inspect:message queue=info inspect:object storage=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible insta |
| 6 | file uploads | 0, 0.14, inspect:web server=info inspect:tls certificate=info install:cache/redis=dependency install:tls certificate/self-signed=installed install:cache/redis=dependency install:cache/redis=dependency install:database/mysql=installed install:search index/elasticsearch=installed install:cache/redis=incompatib | 0, 0.14, install:web server/apache=dependency inspect:tls certificate=info inspect:auth service=info inspect:message queue=info inspect:database=info inspect:object storage=info inspect:cache=info install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:web server/n |
| 7 | background jobs | 1, 0.38, install:database/mysql=dependency install:database/postgres=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=dependency install:search index/elasticsearch=installed install:message queue/rabbitmq=installed inspect:database=info  | 0, 0.00, inspect:search index=info inspect:cache=info inspect:database=info inspect:object storage=info inspect:tls certificate=info inspect:message queue=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed inspect:web server=info install:tls certificate/managed=in |
