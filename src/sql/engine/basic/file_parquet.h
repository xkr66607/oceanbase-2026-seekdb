/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
// Included after the common file reader value definitions.
namespace oceanbase { namespace sql { namespace file_sql {
struct CompactValue {
  int64_t integer=0;
  std::string bytes;
  std::map<int,CompactValue> fields;
  std::vector<CompactValue> list;
  const CompactValue &at(int id) const {static const CompactValue empty;auto it=fields.find(id);return it==fields.end()?empty:it->second;}
};
class CompactReader {
public:
  const std::string &data;size_t pos=0;size_t nodes=0;bool ok=true;
  explicit CompactReader(const std::string &d):data(d){}
  uint8_t byte(){if(pos>=data.size()){ok=false;return 0;}return static_cast<uint8_t>(data[pos++]);}
  uint64_t varint(){uint64_t n=0;for(int i=0;i<10;++i){uint8_t c=byte();if(i==9&&c>1){ok=false;return 0;}n|=uint64_t(c&127)<<(i*7);if(!(c&128))return n;}ok=false;return 0;}
  int64_t zigzag(){uint64_t n=varint();return (n>>1)^-int64_t(n&1);}
  CompactValue value(int type,int depth=0){
    CompactValue v;if(depth>16||++nodes>100000){ok=false;return v;}
    switch(type){
      case 1:v.integer=1;break;case 2:v.integer=0;break;case 3:v.integer=int8_t(byte());break;
      case 4:case 5:case 6:v.integer=zigzag();break;
      case 7:for(int i=0;i<8;++i)byte();break;
      case 8:{uint64_t n=varint();if(n>data.size()-pos){ok=false;break;}v.bytes=data.substr(pos,n);pos+=n;break;}
      case 9:case 10:{uint8_t h=byte();uint64_t n=h>>4;if(n==15)n=varint();if(n>100000){ok=false;break;}for(uint64_t i=0;ok&&i<n;++i)v.list.push_back(value(h&15,depth+1));break;}
      case 12:{int64_t last=0;bool ended=false;for(int count=0;ok&&count<10000;++count){uint8_t h=byte();if(!h){ended=true;break;}int64_t id=(h>>4)?last+(h>>4):zigzag();if(id<=0||id>32767){ok=false;break;}last=id;v.fields.emplace(int(id),value(h&15,depth+1));}if(!ended)ok=false;break;}
      default:ok=false;
    }return v;
  }
};
inline uint32_t little32(const char *p){return uint32_t(uint8_t(p[0]))|(uint32_t(uint8_t(p[1]))<<8)|(uint32_t(uint8_t(p[2]))<<16)|(uint32_t(uint8_t(p[3]))<<24);}
inline uint64_t little64(const char *p){return little32(p)|(uint64_t(little32(p+4))<<32);}
// Raw Snappy block decoding with bounded copy offsets and output size.
inline bool unsnappy(const std::string &in,std::string &out,size_t expected){
  CompactReader r(in);uint64_t n=r.varint();if(!r.ok||n!=expected||n>16*1024*1024)return false;out.clear();out.reserve(n);
  while(r.ok&&r.pos<in.size()&&out.size()<n){uint8_t tag=r.byte();size_t len=0,offset=0;
    if((tag&3)==0){len=(tag>>2)+1;if(len>60){size_t count=len-60;len=0;for(size_t i=0;i<count;++i)len|=size_t(r.byte())<<(i*8);++len;}if(len>n-out.size()||len>in.size()-r.pos)return false;out.append(in,r.pos,len);r.pos+=len;}
    else {if((tag&3)==1){len=4+((tag>>2)&7);offset=((tag&0xe0)<<3)|r.byte();}else {len=1+(tag>>2);int bytes=(tag&3)==2?2:4;for(int i=0;i<bytes;++i)offset|=size_t(r.byte())<<(8*i);}if(offset==0||offset>out.size()||len>n-out.size())return false;for(size_t i=0;i<len;++i)out+=out[out.size()-offset];}
  }return r.ok&&out.size()==n&&r.pos==in.size();
}
inline bool hybrid(const std::string &data,size_t &pos,int width,size_t count,std::vector<uint32_t> &out){
  out.clear();if(width<0||width>32)return false;
  while(out.size()<count){CompactReader r(data);r.pos=pos;uint64_t h=r.varint();pos=r.pos;if(!r.ok||h==0)return false;
    if(!(h&1)){size_t bytes=(width+7)/8;if(bytes>data.size()-pos)return false;uint32_t v=0;for(size_t i=0;i<bytes;++i)v|=uint32_t(uint8_t(data[pos++]))<<(8*i);uint64_t n=h>>1;if(n>count-out.size())return false;out.insert(out.end(),n,v);}
    else {if((h>>1)>(count+7)/8)return false;uint64_t n=(h>>1)*8;uint64_t bits=n*width;if(n>count+7||bits/8>data.size()-pos)return false;for(uint64_t i=0;i<n&&out.size()<count;++i){uint32_t v=0;for(int b=0;b<width;++b){uint64_t bit=i*width+b;v|=uint32_t((uint8_t(data[pos+bit/8])>>(bit%8))&1)<<b;}out.push_back(v);}pos+=bits/8;}
  }return true;
}
class ParquetReader {
  struct Chunk {int physical=0,codec=0,converted=-1;bool optional=false;int64_t offset=0,end=0;std::vector<Cell> values,dict;size_t index=0,memory=0;};
  FILE *file_=nullptr;CompactValue footer_;std::vector<Chunk> chunks_;std::vector<bool> projected_;size_t group_=0;int64_t row_=0,rows_=0;int64_t size_=0;
public:
  void set_projection(const std::vector<int64_t> &ids){projected_.assign(columns.size(),false);for(auto id:ids)if(id>=0&&size_t(id)<columns.size())projected_[id]=true;}
  std::vector<Column> columns;std::string error;
  bool fail(const char *msg){error=msg;return false;}
  bool read(int64_t offset,size_t n,std::string &out){if(offset<0||n>16*1024*1024||offset>size_||n>uint64_t(size_-offset)||fseek(file_,offset,SEEK_SET)!=0)return fail("invalid Parquet offset or resource limit");out.resize(n);if(fread(&out[0],1,n,file_)!=n)return fail("truncated Parquet input");return true;}
  bool open(FILE *file){
    file_=file;error.clear();columns.clear();struct stat st{};if(fstat(fileno(file_),&st)!=0)return fail("cannot stat Parquet");size_=st.st_size;std::string tail,magic;
    if(size_<12||!read(0,4,magic)||magic!="PAR1"||!read(size_-8,8,tail)||tail.substr(4)!="PAR1")return fail("invalid Parquet magic");
    uint32_t n=little32(tail.data());if(n>size_-12||!read(size_-8-n,n,tail))return fail("invalid Parquet footer length");CompactReader compact(tail);footer_=compact.value(12);if(!compact.ok||compact.pos!=tail.size())return fail("invalid Parquet footer");
    const auto &schema=footer_.at(2).list;
    if(schema.size()<2||schema.size()>4097||schema[0].at(5).integer!=int64_t(schema.size()-1))return fail("nested Parquet schema is unsupported");
    for(size_t i=1;i<schema.size();++i){const auto &s=schema[i];if(s.fields.find(1)==s.fields.end()||s.at(3).integer>1||s.at(5).integer)return fail("nested or repeated Parquet columns are unsupported");Type t=TEXT;int physical=s.at(1).integer,converted=s.fields.count(6)?s.at(6).integer:-1;
      if(physical==0)t=BOOL;else if(physical==1||physical==2)t=INTEGER;else if(physical==4||physical==5)t=REAL;else if(physical!=6)return fail("unsupported Parquet physical type");
      if(converted==6)t=DATE;else if(converted==9||converted==10)t=DATETIME;
      if(s.at(4).bytes.empty())return fail("empty Parquet column name");columns.push_back({s.at(4).bytes,t,s.at(3).integer==1,converted==9?3:converted==10?6:0});
    }
    projected_.assign(columns.size(),true);group_=0;return load_group();
  }
  bool rewind(){group_=0;return load_group();}
  bool load_group(){
    chunks_.clear();row_=0;rows_=0;
    if(group_>=footer_.at(4).list.size())return true;
    const auto &g=footer_.at(4).list[group_];rows_=g.at(3).integer;
    if(rows_<0||g.at(1).list.size()!=columns.size())return fail("invalid Parquet row group");
    const auto &schema=footer_.at(2).list;
    for(size_t i=0;i<columns.size();++i){const auto &c=g.at(1).list[i];if(!c.at(1).bytes.empty())return fail("external Parquet chunks are forbidden");const auto &m=c.at(3);Chunk k;
      k.physical=m.at(1).integer;k.codec=m.at(4).integer;k.optional=columns[i].nullable;k.converted=schema[i+1].fields.count(6)?schema[i+1].at(6).integer:-1;
      k.offset=m.at(9).integer;if(m.fields.count(11))k.offset=std::min(k.offset,m.at(11).integer);k.end=k.offset+m.at(7).integer;
      if(k.codec!=0&&k.codec!=1)return fail("unsupported Parquet compression");if(k.offset<4||k.end<k.offset||k.end>size_||m.at(5).integer!=rows_)return fail("invalid Parquet column chunk");chunks_.push_back(std::move(k));
    }return true;
  }
  bool plain(const std::string &data,size_t &p,size_t n,const Chunk &k,std::vector<Cell> &out){
    out.clear();if(n>262144)return fail("Parquet page value limit exceeded");
    for(size_t i=0;i<n;++i){Cell c;c.null=false;size_t bytes=k.physical==0?0:k.physical==1||k.physical==4?4:8;
      if(k.physical==6){if(data.size()-p<4)return fail("truncated Parquet byte array");bytes=little32(data.data()+p);p+=4;if(bytes>data.size()-p)return fail("invalid Parquet byte array");c.text=data.substr(p,bytes);p+=bytes;}
      else if(k.physical==0){size_t index=p+i/8;if(index>=data.size())return fail("truncated Parquet boolean");c.text=(uint8_t(data[index])&(1<<(i%8)))?"true":"false";}
      else {if(bytes>data.size()-p)return fail("truncated Parquet plain value");uint64_t raw=bytes==4?little32(data.data()+p):little64(data.data()+p);p+=bytes;
        if(k.physical==4){uint32_t bits=raw;float v;memcpy(&v,&bits,4);char b[64];snprintf(b,sizeof(b),"%.9g",double(v));c.text=b;}
        else if(k.physical==5){double v;memcpy(&v,&raw,8);char b[64];snprintf(b,sizeof(b),"%.17g",v);c.text=b;}
        else {int64_t integer=bytes==4?int64_t(int32_t(raw)):int64_t(raw);if(k.converted==9){if(integer>INT64_MAX/1000||integer<INT64_MIN/1000)return fail("Parquet timestamp overflow");integer*=1000;}c.text=std::to_string(integer);}
      }out.push_back(std::move(c));
    }if(k.physical==0)p+=(n+7)/8;return true;
  }
  bool page(Chunk &k){
    while(k.offset<k.end){std::string header;size_t n=std::min<int64_t>(65536,k.end-k.offset);if(!read(k.offset,n,header))return false;CompactReader r(header);CompactValue h=r.value(12);if(!r.ok)return fail("invalid Parquet page header");
      int64_t compressed=h.at(3).integer,uncompressed=h.at(2).integer;int type=h.at(1).integer;
      if(compressed<0||uncompressed<0||compressed>16*1024*1024||uncompressed>16*1024*1024)return fail("Parquet page size limit exceeded");
      k.offset+=r.pos;std::string encoded,data;if(!read(k.offset,compressed,encoded))return false;k.offset+=compressed;if(k.offset>k.end)return fail("Parquet page exceeds chunk");
      size_t level_bytes=0;
      if(type==3){int64_t def=h.at(8).at(5).integer,rep=h.at(8).at(6).integer;if(def<0||rep!=0||def>compressed||def>uncompressed)return fail("invalid Parquet V2 levels");level_bytes=def;}
      bool compressed_page=type!=3||!h.at(8).fields.count(7)||h.at(8).at(7).integer!=0;
      if(k.codec==1&&compressed_page){std::string payload;if(!unsnappy(encoded.substr(level_bytes),payload,uncompressed-level_bytes))return fail("invalid Parquet Snappy block");data=encoded.substr(0,level_bytes)+payload;}else {data=std::move(encoded);if(data.size()!=uint64_t(uncompressed))return fail("invalid Parquet page length");}
      size_t p=0;
      if(type==2){const auto &dh=h.at(7);if(dh.at(2).integer!=0||dh.at(1).integer<0||!plain(data,p,dh.at(1).integer,k,k.dict))return fail("invalid Parquet dictionary");continue;}
      if(type!=0&&type!=3)return fail("unsupported Parquet page version");const auto &dh=h.at(type==3?8:5);int64_t count=dh.at(1).integer;if(count<=0||count>262144)return fail("invalid Parquet value count");
      std::vector<uint32_t> defined(count,1),indexes;
      if(k.optional){uint32_t len=level_bytes;if(type==0){if(data.size()<4)return fail("truncated Parquet levels");len=little32(data.data());p=4;}if(len>data.size()-p)return fail("invalid Parquet level length");std::string levels=data.substr(p,len);size_t lp=0;if(!hybrid(levels,lp,1,count,defined))return fail("invalid Parquet definition levels");p+=len;}
      size_t present=std::count(defined.begin(),defined.end(),1);std::vector<Cell> values;
      int encoding=dh.at(type==3?4:2).integer;
      if(encoding==0){if(!plain(data,p,present,k,values))return false;}
      else if(encoding==2||encoding==8){if(p>=data.size())return fail("truncated Parquet dictionary indexes");int width=uint8_t(data[p++]);if(!hybrid(data,p,width,present,indexes))return fail("invalid Parquet dictionary indexes");for(auto idx:indexes){if(idx>=k.dict.size())return fail("Parquet dictionary index outside bounds");values.push_back(k.dict[idx]);}}
      else return fail("unsupported Parquet data encoding");
      k.values.clear();k.index=0;size_t i=0;for(auto d:defined){if(d>1)return fail("invalid Parquet definition level");k.values.push_back(d?values[i++]:Cell{});}k.memory=0;for(const auto &v:k.values)k.memory+=v.text.size()+sizeof(Cell);for(const auto &v:k.dict)k.memory+=v.text.size()+sizeof(Cell);return true;
    }return fail("Parquet column ended before row group");
  }
  bool next(std::vector<Cell> &row){
    while(row_>=rows_){if(group_>=footer_.at(4).list.size())return false;++group_;if(!load_group())return false;if(group_>=footer_.at(4).list.size())return false;}
    row.clear();size_t memory=0;for(size_t col=0;col<chunks_.size();++col){auto &k=chunks_[col];if(!projected_[col]){row.push_back(Cell{});continue;}if(k.index==k.values.size()&&!page(k))return false;row.push_back(k.values[k.index++]);memory+=k.memory;if(memory>128*1024*1024)return fail("Parquet scan memory limit exceeded");}++row_;return true;
  }
};
}}}
